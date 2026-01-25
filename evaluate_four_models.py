#!/usr/bin/env python3
"""
Retailrocket 四个模型评估脚本
评估模型: Popularity Baseline, ItemCF, ALS, Transformer (SASRec)
使用测试集计算指标: Precision@10, Recall@10, NDCG@10, HitRate@10
"""

import os
import json
import math
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS
import torch
import torch.nn as nn

# 配置
MODEL_K = 10
RESULT_FILE = "/home/hduser/桌面/project/evaluation_four_models.json"
MODEL_BASE = "/home/hduser/桌面/project/model_store_stage4"
TRANSFORMER_MODEL_PATH = "/home/hduser/桌面/project/model_store_transformer/transformer_model.pt"
# 使用本地路径
EVENTS_PATH = "file:///home/hduser/桌面/project/cleaned_results/events_cleaned"

# Transformer 模型定义 (从 train_transformer_recsys.py 复制)
class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)
        outputs += inputs
        return outputs

class SASRecBlock(nn.Module):
    def __init__(self, hidden_units, dropout_rate, num_heads):
        super(SASRecBlock, self).__init__()
        self.attention = nn.MultiheadAttention(hidden_units, num_heads, dropout=dropout_rate)
        self.feed_forward = PointWiseFeedForward(hidden_units, dropout_rate)
        self.layernorm1 = nn.LayerNorm(hidden_units, eps=1e-6)
        self.layernorm2 = nn.LayerNorm(hidden_units, eps=1e-6)

    def forward(self, seqs, mask):
        seqs_norm = self.layernorm1(seqs)
        attn_out, _ = self.attention(seqs_norm, seqs_norm, seqs_norm, attn_mask=mask)
        seqs = seqs + attn_out
        seqs = self.layernorm2(seqs + self.feed_forward(seqs))
        return seqs

class SASRec(nn.Module):
    def __init__(self, item_num, hidden_units, num_blocks, num_heads, dropout_rate, max_len):
        super(SASRec, self).__init__()
        self.item_num = item_num
        self.hidden_units = hidden_units
        self.max_len = max_len
        self.item_emb = nn.Embedding(item_num + 1, hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden_units)
        self.emb_dropout = nn.Dropout(p=dropout_rate)
        self.blocks = nn.ModuleList([SASRecBlock(hidden_units, dropout_rate, num_heads) for _ in range(num_blocks)])
        self.out = nn.Linear(hidden_units, item_num + 1)

    def forward(self, seqs):
        seqs_emb = self.item_emb(seqs) + self.pos_emb(torch.arange(seqs.size(1), device=seqs.device))
        seqs_emb = self.emb_dropout(seqs_emb)
        mask = torch.triu(torch.ones(seqs.size(1), seqs.size(1)), diagonal=1).bool().to(seqs.device)
        for block in self.blocks:
            seqs_emb = block(seqs_emb, mask)
        logits = self.out(seqs_emb)
        return logits

def calculate_metrics(recommended_items, ground_truth_items, k=10):
    """
    计算 Top-K 指标
    """
    if not recommended_items:
        return {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "hit": 0.0}

    rec_k = recommended_items[:k]
    gt_set = set(ground_truth_items)

    hits = sum(1 for item in rec_k if item in gt_set)
    hit_rate = 1.0 if hits > 0 else 0.0
    precision = hits / k
    recall = hits / len(gt_set) if gt_set else 0.0

    dcg = 0.0
    for i, item in enumerate(rec_k):
        if item in gt_set:
            dcg += 1.0 / math.log2(i + 2)

    idcg = 0.0
    for i in range(min(len(gt_set), k)):
        idcg += 1.0 / math.log2(i + 2)

    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "hit": hit_rate
    }

def load_popularity_model(spark):
    """加载 Popularity 模型"""
    popularity_path = os.path.join(MODEL_BASE, "popularity_top20")
    if not os.path.exists(popularity_path):
        print("Popularity model not found, skipping")
        return None
    try:
        df = spark.read.parquet(popularity_path)
        top_items = [row['itemid'] for row in df.orderBy(F.desc("popularity_score")).collect()]
        return top_items
    except Exception as e:
        print(f"Error loading popularity model: {e}")
        return None

def load_itemcf_model(spark):
    """加载 ItemCF 模型"""
    itemcf_path = os.path.join(MODEL_BASE, "itemcf_top10")
    if not os.path.exists(itemcf_path):
        print("ItemCF model not found, skipping")
        return None
    try:
        df = spark.read.parquet(itemcf_path)
        sim_dict = {}
        for row in df.collect():
            item_a = row['item_a']
            item_b = row['item_b']
            count = row['cooc_count']
            if item_a not in sim_dict:
                sim_dict[item_a] = []
            sim_dict[item_a].append((item_b, count))
        # Sort by count
        for item in sim_dict:
            sim_dict[item].sort(key=lambda x: x[1], reverse=True)
        return sim_dict
    except Exception as e:
        print(f"Error loading itemcf model: {e}")
        return None

def load_als_model(spark):
    """加载 ALS 模型"""
    als_path = os.path.join(MODEL_BASE, "als_model")
    if not os.path.exists(als_path):
        print("ALS model not found, skipping")
        return None
    try:
        model = ALS.load(als_path)
        return model
    except Exception as e:
        print(f"Error loading ALS model: {e}")
        return None

def load_transformer_model(item_num, hidden_units=64, num_blocks=3, num_heads=4, dropout_rate=0.5, max_len=50):
    """加载 Transformer 模型"""
    if not os.path.exists(TRANSFORMER_MODEL_PATH):
        print("Transformer model not found, skipping")
        return None
    try:
        checkpoint = torch.load(TRANSFORMER_MODEL_PATH, map_location='cpu')
        # 使用 checkpoint 中的 item_num
        saved_item_num = checkpoint.get('item_num', item_num)
        model = SASRec(saved_item_num, hidden_units, num_blocks, num_heads, dropout_rate, max_len)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model
    except Exception as e:
        print(f"Error loading transformer model: {e}")
        return None

def get_user_history(spark, user_id, test_df):
    """获取用户的测试集历史行为"""
    history = test_df.filter(F.col("visitorid") == user_id).select("itemid").collect()
    return [row['itemid'] for row in history]

def recommend_popularity(top_items, history, k=10):
    """Popularity 推荐"""
    recs = [item for item in top_items if item not in history][:k]
    return recs

def recommend_itemcf(sim_dict, history, k=10):
    """ItemCF 推荐"""
    candidates = set()
    for item in history:
        if item in sim_dict:
            for sim_item, _ in sim_dict[item][:k]:
                if sim_item not in history:
                    candidates.add(sim_item)
    return list(candidates)[:k]

def recommend_als(model, user_id, spark, k=10):
    """ALS 推荐"""
    try:
        user_df = spark.createDataFrame([(user_id,)], ["visitorid"])
        recs_df = model.recommendForUserSubset(user_df, k)
        recs = recs_df.collect()
        if recs:
            return [r.itemid for r in recs[0].recommendations]
    except:
        pass
    return []

def recommend_transformer(model, user_seq, item_num, max_len=50, k=10):
    """Transformer 推荐"""
    if model is None or not user_seq:
        return []
    # Prepare sequence
    seq = [0] * (max_len - len(user_seq)) + user_seq[-max_len:]
    seq_tensor = torch.tensor([seq], dtype=torch.long)
    with torch.no_grad():
        logits = model(seq_tensor)
        last_logits = logits[0, -1, 1:]  # Exclude padding
        top_k = torch.topk(last_logits, k).indices.tolist()
        recs = [idx + 1 for idx in top_k]  # +1 because item ids start from 1
    return recs

def main():
    print("开始评估四个模型...")

    # 初始化 Spark
    spark = SparkSession.builder \
        .appName("EvaluateFourModels") \
        .config("spark.master", "local[*]") \
        .config("spark.hadoop.fs.defaultFS", "file:///") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    # 读取数据
    events_df = spark.read.csv(EVENTS_PATH, header=True, inferSchema=True)

    # 生成评分
    events_scored = events_df.withColumn(
        "rating",
        F.when(F.col("event") == "view", 1)
        .when(F.col("event") == "addtocart", 3)
        .when(F.col("event") == "transaction", 5)
        .otherwise(1)
    )

    user_item_ratings = events_scored.groupBy("visitorid", "itemid") \
        .agg(F.sum("rating").alias("total_rating"))

    # 划分数据集 (与训练脚本一致)
    train_df, val_df, test_df = user_item_ratings.randomSplit([0.7, 0.2, 0.1], seed=42)

    # 获取所有 itemid 用于 Transformer
    all_items = user_item_ratings.select("itemid").distinct().collect()
    item_num = len(all_items)
    item_id_map = {row['itemid']: idx + 1 for idx, row in enumerate(all_items)}  # 1-based

    # 加载模型
    pop_model = load_popularity_model(spark)
    itemcf_model = load_itemcf_model(spark)
    als_model = load_als_model(spark)
    transformer_model = load_transformer_model(item_num)

    # 获取测试用户
    test_users = test_df.select("visitorid").distinct().limit(1000).collect()  # 采样1000用户
    test_user_ids = [row['visitorid'] for row in test_users]

    metrics = {
        "Popularity": {"precision": [], "recall": [], "ndcg": [], "hit": []},
        "ItemCF": {"precision": [], "recall": [], "ndcg": [], "hit": []},
        "ALS": {"precision": [], "recall": [], "ndcg": [], "hit": []},
        "Transformer": {"precision": [], "recall": [], "ndcg": [], "hit": []}
    }

    for user_id in test_user_ids:
        history = get_user_history(spark, user_id, test_df)
        if not history:
            continue
        ground_truth = history  # 测试集中的所有行为作为 ground truth

        # Popularity
        if pop_model:
            recs = recommend_popularity(pop_model, history, MODEL_K)
            m = calculate_metrics(recs, ground_truth, MODEL_K)
            for key in metrics["Popularity"]:
                metrics["Popularity"][key].append(m[key])

        # ItemCF
        if itemcf_model:
            recs = recommend_itemcf(itemcf_model, history, MODEL_K)
            m = calculate_metrics(recs, ground_truth, MODEL_K)
            for key in metrics["ItemCF"]:
                metrics["ItemCF"][key].append(m[key])

        # ALS
        if als_model:
            recs = recommend_als(als_model, user_id, spark, MODEL_K)
            m = calculate_metrics(recs, ground_truth, MODEL_K)
            for key in metrics["ALS"]:
                metrics["ALS"][key].append(m[key])

        # Transformer
        if transformer_model:
            # 需要用户序列，假设使用训练集历史 + 测试集历史的一部分
            # 这里简化，使用测试集历史作为序列
            seq = [item_id_map.get(item, 0) for item in history]
            recs = recommend_transformer(transformer_model, seq, item_num, k=MODEL_K)
            m = calculate_metrics(recs, ground_truth, MODEL_K)
            for key in metrics["Transformer"]:
                metrics["Transformer"][key].append(m[key])

    # 计算平均值
    results = {}
    for model in metrics:
        results[model] = {}
        for metric in metrics[model]:
            values = metrics[model][metric]
            if values:
                results[model][f"{metric.capitalize()}@{MODEL_K}"] = np.mean(values)
            else:
                results[model][f"{metric.capitalize()}@{MODEL_K}"] = 0.0

    # 保存结果
    with open(RESULT_FILE, 'w') as f:
        json.dump(results, f, indent=2)

    print("评估完成，结果保存到:", RESULT_FILE)
    print(json.dumps(results, indent=2))

    spark.stop()

if __name__ == "__main__":
    main()