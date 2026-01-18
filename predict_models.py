#!/usr/bin/env python3
"""
Retailrocket 推荐模型预测脚本 (Stage 4)
功能: 加载 MODEL_BASE 下的 6 个预训练模型，对指定用户进行推荐演示
"""

import os
import logging
from typing import Dict, List, Tuple
import torch
from torch import nn
import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALSModel

MODEL_BASE = "/home/hduser/桌面/project/model_store_stage4"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ================= 工具函数 =================

def load_item_category_map(spark: SparkSession) -> Dict[int, Tuple[int, int]]:
    """加载商品类目映射 (Item -> Category, Parent)"""
    try:
        props1 = spark.read.csv("file:///home/hduser/桌面/project/Retailrocket_dataset/item_properties_part1.csv", header=True, inferSchema=True)
        props2 = spark.read.csv("file:///home/hduser/桌面/project/Retailrocket_dataset/item_properties_part2.csv", header=True, inferSchema=True)
        props = props1.unionByName(props2)
        
        cat_map_df = props.filter(F.col("property") == "categoryid").select(
            F.col("itemid").cast("int").alias("itemid"),
            F.col("value").cast("int").alias("categoryid")
        )
        cat_tree = spark.read.csv("file:///home/hduser/桌面/project/Retailrocket_dataset/category_tree.csv", header=True, inferSchema=True)
        
        joined = cat_map_df.join(cat_tree, "categoryid", "left")
        
        mapping = {}
        rows = joined.collect()
        for row in rows:
            if row.itemid is not None and row.categoryid is not None:
                pid = int(row.parentid) if row.parentid is not None else -1
                mapping[int(row.itemid)] = (int(row.categoryid), pid)
        return mapping
    except Exception as e:
        logger.warning(f"无法加载类目表: {e}")
        return {}

def format_recs(items: List[int], cat_map: Dict[int, Tuple[int, int]]) -> List[str]:
    """格式化输出: ItemID (Category: X, Parent: Y)"""
    res = []
    for item in items:
        cat, parent = cat_map.get(item, (None, None))
        if cat is None:
            res.append(f"{item}")
        else:
            p_txt = parent if parent != -1 else "root"
            res.append(f"{item}(类目:{cat},父:{p_txt})")
    return res

# ================= NCF 模型结构 (需与训练一致) =================
class NeuMF(nn.Module):
    def __init__(self, num_users, num_items, factors=16):
        super().__init__()
        self.user_gmf = nn.Embedding(num_users, factors)
        self.item_gmf = nn.Embedding(num_items, factors)
        self.user_mlp = nn.Embedding(num_users, factors)
        self.item_mlp = nn.Embedding(num_items, factors)
        self.mlp = nn.Sequential(
            nn.Linear(factors * 2, factors * 2),
            nn.ReLU(),
            nn.Linear(factors * 2, factors),
            nn.ReLU(),
        )
        self.fc = nn.Linear(factors * 2, 1)

    def forward(self, u, i):
        gmf = self.user_gmf(u) * self.item_gmf(i)
        mlp = self.mlp(torch.cat([self.user_mlp(u), self.item_mlp(i)], dim=1))
        x = torch.cat([gmf, mlp], dim=1)
        return torch.sigmoid(self.fc(x)).squeeze(1)

# ================= 模型加载与包装 =================

class PredictorSystem:
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.cat_map = load_item_category_map(spark)
        
        # 1. Popularity
        logger.info("loading Popularity...")
        pop_df = spark.read.parquet(os.path.join("file://" + MODEL_BASE, "popularity_top100"))
        self.top_items = [row.itemid for row in pop_df.limit(50).collect()]
        
        # 2. ItemCF (sim dict)
        logger.info("loading ItemCF...")
        sim_df = spark.read.parquet(os.path.join("file://" + MODEL_BASE, "itemcf_sim_matrix"))
        self.sim_dict = {}
        for row in sim_df.collect():
            self.sim_dict.setdefault(int(row.item_a), []).append((int(row.item_b), float(row.cooc_count)))
            
        # 3. ALS
        logger.info("loading ALS...")
        self.als_model = ALSModel.load(os.path.join("file://" + MODEL_BASE, "als_model"))
        
        # 4. NCF
        logger.info("loading NCF...")
        ncf_path = os.path.join(MODEL_BASE, "ncf_neumf/model.pt")
        if os.path.exists(ncf_path):
            checkpoint = torch.load(ncf_path, weights_only=False)
            self.u2i = checkpoint['u2i']
            self.i2i = checkpoint['i2i']
            self.ncf_net = NeuMF(checkpoint['num_users'], checkpoint['num_items'])
            self.ncf_net.load_state_dict(checkpoint['state_dict'])
            self.ncf_net.eval()
            self.ncf_available = True
        else:
            self.ncf_available = False
            
        # 6. SASRec (Trans Matrix)
        logger.info("loading SASRec Matrix...")
        trans_df = spark.read.parquet(os.path.join("file://" + MODEL_BASE, "sasrec_trans_matrix"))
        self.trans_dict = {}
        for row in trans_df.collect():
            self.trans_dict.setdefault(int(row.itemid), []).append((int(row.next_item), float(row.cnt)))

    def recommend_popularity(self, k=3, filter_items=[]):
        filtered = [x for x in self.top_items if x not in filter_items]
        return filtered[:k]

    def recommend_itemcf(self, history_item, k=3):
        candidates = self.sim_dict.get(history_item, [])
        # 排序取 Top K
        sorted_cand = sorted(candidates, key=lambda x: x[1], reverse=True)
        return [x[0] for x in sorted_cand[:k]]

    def recommend_als(self, user_id, k=3):
        user_df = self.spark.createDataFrame([(user_id,)], ["visitorid"])
        try:
            recs = self.als_model.recommendForUserSubset(user_df, k).collect()
            if recs:
                return [x.itemid for x in recs[0].recommendations]
        except:
            pass
        return []

    def recommend_ncf(self, user_id, cand_pool=None, k=3):
        if not self.ncf_available or user_id not in self.u2i:
            return []
        
        if cand_pool is None:
            cand_pool = self.top_items  # 默认在热门里重排序
            
        u_idx_val = self.u2i[user_id]
        candidates = [c for c in cand_pool if c in self.i2i]
        
        if not candidates:
            return []

        u_tensor = torch.tensor([u_idx_val] * len(candidates), dtype=torch.long)
        i_tensor = torch.tensor([self.i2i[c] for c in candidates], dtype=torch.long)
        
        with torch.no_grad():
            scores = self.ncf_net(u_tensor, i_tensor).numpy()
            
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [x[0] for x in ranked[:k]]

    def recommend_din_lite(self, history_items, k=3):
        """DIN-lite: 加权 ItemCF。根据近期历史序列投票"""
        scores = {}
        for idx, item in enumerate(history_items):
            # 时间越近权重越大
            weight = 1.0 / (idx + 1)
            sims = self.sim_dict.get(item, [])
            for cand, score in sims:
                scores[cand] = scores.get(cand, 0) + score * weight
        
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        # 过滤已看过的
        final = [x[0] for x in ranked if x[0] not in history_items]
        return final[:k]

    def recommend_sasrec_lite(self, history_items, k=3):
        """SASRec-lite: 基于最近一个 Item 的转移概率 (Markov Chain)"""
        if not history_items:
            return []
        last_item = history_items[0]
        transitions = self.trans_dict.get(last_item, [])
        sorted_trans = sorted(transitions, key=lambda x: x[1], reverse=True)
        # 过滤
        res = [x[0] for x in sorted_trans if x[0] not in history_items]
        return res[:k]

def main():
    spark = SparkSession.builder \
        .appName("Retailrocket_Predict_Stage4") \
        .config("spark.driver.memory", "4g") \
        .config("spark.master", "local[*]") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # 初始化系统
    system = PredictorSystem(spark)
    
    # 读取原始数据用于获取测试用户历史
    events = spark.read.csv("hdfs://node01:9000/user/hduser/retailrocket/cleaned_results/events_cleaned", header=True, inferSchema=True)
    
    # 随机抽取 3 个产生过购买的用户
    sample_users = events.filter("event = 'transaction'").select("visitorid").distinct().take(3)
    user_ids = [r.visitorid for r in sample_users]
    
    print("\n" + "="*50)
    print("      Retailrocket 推荐模型演示 (6合1)")
    print("="*50)

    for uid in user_ids:
        print(f"\n>>>> [用户ID: {uid}] 推荐分析:")
        
        # 获取历史
        history_rows = events.filter(F.col("visitorid")==uid).orderBy(F.desc("timestamp")).limit(5).collect()
        history_items = [r.itemid for r in history_rows]
        print(f"👤 最近行为: {history_items}")

        # 1. Popularity
        rec1 = system.recommend_popularity(3, history_items)
        print(f"🔥 [模型1 Popularity] : {format_recs(rec1, system.cat_map)}")

        # 2. ItemCF
        rec2 = []
        if history_items:
             rec2 = system.recommend_itemcf(history_items[0])
        print(f"🔗 [模型2 ItemCF]     : {format_recs(rec2, system.cat_map)}")
        
        # 3. ALS
        rec3 = system.recommend_als(uid)
        print(f"🧠 [模型3 ALS]        : {format_recs(rec3, system.cat_map)}")
        
        # 4. NCF
        rec4 = system.recommend_ncf(uid, system.top_items + rec2 + rec3) # 在这些候选集中重排
        print(f"🤖 [模型4 NCF]        : {format_recs(rec4, system.cat_map)}")
        
        # 5. DIN
        rec5 = system.recommend_din_lite(history_items)
        print(f"🎯 [模型5 DIN-lite]   : {format_recs(rec5, system.cat_map)}")
        
        # 6. SASRec
        rec6 = system.recommend_sasrec_lite(history_items)
        print(f"⚡ [模型6 SASRec-lite]: {format_recs(rec6, system.cat_map)}")
        
    spark.stop()

if __name__ == "__main__":
    main()
