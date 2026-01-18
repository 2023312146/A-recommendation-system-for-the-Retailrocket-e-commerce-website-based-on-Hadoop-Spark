#!/usr/bin/env python3
"""
Retailrocket 推荐模型集 (Spark版) - 阶段 4/5
包含: Popularity Baseline, ItemCF, ALS, NCF(NeuMF)
说明:
- 深度模型采用轻量实现 (样本裁剪 + 可选 torch), 默认可运行的部分将完成并保存模型/结果
- 若缺少 torch, 脚本会跳过 NCF 并提示如何安装
"""
import os
import shutil
import subprocess
import time
import random
from typing import Dict, List, Tuple
# import numpy as np  # 很多地方需用到，但在函数内引用也可，这里保留引用习惯
import numpy as np
try:
    import torch
except ImportError:
    pass  # 后续通过 try-except 处理

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.recommendation import ALS


MODEL_BASE = "/home/hduser/桌面/project/model_store_stage4"
HDFS_ROOT = "hdfs://node01:9000"
HDFS_MODEL_BASE = f"{HDFS_ROOT}/user/hduser/project/model_store_stage4_hdfs"
DEEP_SAMPLE_LIMIT = 200_000  # 限制深度模型采样量，避免单机跑太久


def ensure_clean_dir(path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def load_item_category_map(spark: SparkSession) -> Dict[int, Tuple[int, int]]:
    """返回 item -> (categoryid, parentid) 映射。若缺字段则返回空映射。"""
    try:
        # HDFS 路径
        props1_path = f"{HDFS_ROOT}/user/hduser/retailrocket/item_properties_part1/item_properties_part1.csv"
        props2_path = f"{HDFS_ROOT}/user/hduser/retailrocket/item_properties_part2/item_properties_part2.csv"
        tree_path = f"{HDFS_ROOT}/user/hduser/retailrocket/category_tree/category_tree.csv"

        print(f"Loading category map from HDFS:\n  {props1_path}\n  {props2_path}\n  {tree_path}")

        props1 = spark.read.csv(props1_path, header=True, inferSchema=True)
        props2 = spark.read.csv(props2_path, header=True, inferSchema=True)
        props = props1.unionByName(props2)
        
        cat_map_df = props.filter(F.col("property") == "categoryid").select(
            F.col("itemid").cast("int").alias("itemid"),
            F.col("value").cast("int").alias("categoryid"),
        )

        cat_tree = spark.read.csv(tree_path, header=True, inferSchema=True)

        joined = cat_map_df.join(cat_tree, "categoryid", "left")
        mapping = {
            int(row.itemid): (int(row.categoryid), int(row.parentid) if row.parentid is not None else -1)
            for row in joined.collect()
            if row.itemid is not None and row.categoryid is not None
        }
        return mapping
    except Exception as exc:  # noqa: BLE001
        print(f"[告警] 无法加载类目信息: {exc}")
        return {}


def format_items_with_category(items: List[int], cat_map: Dict[int, Tuple[int, int]]) -> List[str]:
    formatted = []
    for item in items:
        cat, parent = cat_map.get(item, (None, None))
        if cat is None:
            formatted.append(f"{item} (类目未知)")
        else:
            parent_txt = parent if parent is not None and parent != -1 else "root"
            formatted.append(f"{item} (类目:{cat}, 父类:{parent_txt})")
    return formatted


def train_ncf_light(user_item_ratings, candidate_items: List[int]):
    """轻量 NCF/NeuMF 训练（若 torch 可用）。返回可调用预测函数或 None。"""
    try:
        # 局部引用，避免无 torch 环境直接报错
        import torch
        from torch import nn, optim
    except Exception as exc:  # noqa: BLE001
        print(f"[告警] 未安装 torch，跳过 NCF: {exc}")
        return None

    print("\n[模型 4] 训练 NCF / NeuMF (轻量版)...")
    pdf = user_item_ratings.limit(DEEP_SAMPLE_LIMIT).toPandas()
    if pdf.empty:
        print("[告警] 数据为空，跳过 NCF")
        return None

    # 建立 id 映射
    users = pdf["visitorid"].unique()
    items = pdf["itemid"].unique()
    u2i = {u: idx for idx, u in enumerate(users)}
    i2i = {it: idx for idx, it in enumerate(items)}

    pdf["u_idx"] = pdf["visitorid"].map(u2i)
    pdf["i_idx"] = pdf["itemid"].map(i2i)
    ratings = torch.tensor(pdf["total_rating"].values, dtype=torch.float32)

    # 负采样: 简单随机配对
    # 正负样本 1:1
    import numpy as np

    neg_users = np.random.choice(pdf["u_idx"], size=len(pdf))
    neg_items = np.random.choice(list(i2i.values()), size=len(pdf))
    neg_labels = torch.zeros(len(pdf))
    pos_labels = torch.ones(len(pdf))

    u_tensor = torch.tensor(pdf["u_idx"].values, dtype=torch.long)
    i_tensor = torch.tensor(pdf["i_idx"].values, dtype=torch.long)

    inputs_u = torch.cat([u_tensor, torch.tensor(neg_users, dtype=torch.long)])
    inputs_i = torch.cat([i_tensor, torch.tensor(neg_items, dtype=torch.long)])
    labels = torch.cat([pos_labels, neg_labels])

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

    model = NeuMF(len(users), len(items))
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    bce = nn.BCELoss()

    model.train()
    epochs = 2
    batch = 4096
    for epoch in range(epochs):
        perm = torch.randperm(len(labels))
        inputs_u_e = inputs_u[perm]
        inputs_i_e = inputs_i[perm]
        labels_e = labels[perm]
        for start in range(0, len(labels), batch):
            end = start + batch
            u_b = inputs_u_e[start:end]
            i_b = inputs_i_e[start:end]
            l_b = labels_e[start:end]
            
            pred = model(u_b, i_b)
            loss = bce(pred, l_b)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"NCF Epoch {epoch+1}/{epochs} loss={loss.item():.4f}")

    # 保存模型与映射
    ncf_dir = os.path.join(MODEL_BASE, "ncf_neumf")
    ensure_clean_dir(ncf_dir)
    torch.save({
        "state_dict": model.state_dict(),
        "u2i": u2i,
        "i2i": i2i,
        "users": list(users),
        "items": list(items),
    }, os.path.join(ncf_dir, "model.pt"))
    print(f"NCF 模型已保存: {ncf_dir}")

    # 推理函数：对指定用户，在候选集上打分
    def predict(user_raw, candidates: List[int], k=3):
        if user_raw not in u2i:
            # 随机推荐或者降级到 Popularity
            return candidates[:k]
        u_idx = torch.tensor([u2i[user_raw]] * len(candidates), dtype=torch.long)
        cand_idx = torch.tensor([i2i.get(c, 0) for c in candidates], dtype=torch.long)
        model.eval()
        with torch.no_grad():
            scores = model(u_idx, cand_idx).numpy()
        ranked = [c for _, c in sorted(zip(scores, candidates), reverse=True)]
        return ranked[:k]

    return predict





def main():
    print("=" * 60)
    print("Retailrocket 推荐模型训练与预测 - 启动")
    print("=" * 60)

    ensure_clean_dir(MODEL_BASE)

    # 1. 初始化 Spark
    # 注意：移除 master("local[*]") 以支持集群提交
    spark = SparkSession.builder \
        .appName("Retailrocket_RecSys_Stage4_Cluster") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")

    # 2. 读取清洗后的数据
    print("读取数据中 (HDFS)...")
    
    events_input_path = f"{HDFS_ROOT}/user/hduser/retailrocket/cleaned_results/events_cleaned"
    print(f"Reading events from: {events_input_path}")
    
    events_df = spark.read.csv(
        events_input_path,
        header=True,
        inferSchema=True,
    )
    
    # 2.1 数据预处理：生成隐式评分 (Rating)
    # view=1, addtocart=3, transaction=5
    events_scored = events_df.withColumn(
        "rating",
        F.when(F.col("event") == "view", 1)
        .when(F.col("event") == "addtocart", 3)
        .when(F.col("event") == "transaction", 5)
        .otherwise(1)
    )
    
    # 聚合用户对同一商品的多次行为 (取最大值或求和)
    # 这里我们用 sum，代表用户对该商品的感兴趣程度累加
    user_item_ratings = events_scored.groupBy("visitorid", "itemid") \
        .agg(F.sum("rating").alias("total_rating"))
        
    print(f"用户-商品 交互对数量: {user_item_ratings.count()}")

    # ==========================================================
    # 0️⃣: 数据集切分 (Train/Val/Test = 7:2:1)
    # ==========================================================
    print("\n[数据切分] 正在按照 7:2:1 比例划分 Train/Val/Test ...")
    train_df, val_df, test_df = user_item_ratings.randomSplit([0.7, 0.2, 0.1], seed=42)
    
    # 缓存训练集以加速后续复用
    train_df.cache()
    
    print(f"Train 集数量: {train_df.count()}")
    print(f"Val   集数量: {val_df.count()}")
    print(f"Test  集数量: {test_df.count()}")

    # 类目映射用于解释型输出
    item_cat_map = load_item_category_map(spark)

    # ==========================================================
    # 模型 1️⃣：Popularity Baseline (基线)
    # 逻辑：统计过去全网最热门 TOP N 商品
    # 原因：冷启动用户，或者“大家都得看”的引流品
    # ==========================================================
    print("\n[模型 1] 训练 Popularity Baseline (Based on Train Set)...")
    
    popularity_df = train_df.groupBy("itemid") \
        .agg(F.sum("total_rating").alias("popularity_score")) \
        .orderBy(F.desc("popularity_score")) \
        .limit(20) # 取 Top 20
    
    # 将热门商品收集到 Driver 端作为广播变量 (List)
    top_items = [row['itemid'] for row in popularity_df.collect()]
    print(f"热门商品 Top 5: {top_items[:5]}")

    # 保存热度榜单 (To HDFS)
    popularity_out = os.path.join(HDFS_MODEL_BASE, "popularity_top20")
    print(f"Saving Popularity model to HDFS: {popularity_out}")
    popularity_df.write.mode("overwrite").parquet(popularity_out)

    # ------------------
    # 同步回本地以便后续流程统一使用
    # ------------------
    print("Synching popularity model to local...")
    try:
        ensure_clean_dir(os.path.join(MODEL_BASE, "popularity_top20"))
    except Exception:
        pass # ignore
    
    cmd = f"hdfs dfs -get -f {popularity_out} {MODEL_BASE}"
    print(f"Executing: {cmd}")
    subprocess.call(cmd, shell=True)

    # ==========================================================
    # 模型 2️⃣：ItemCF (协同过滤 - 简化版)
    # 逻辑：计算商品相似度矩阵 (Co-occurrence)
    # 这里的 ItemCF 是基于统计的：多少人同时看了 Item A 和 Item B
    # ==========================================================
    print("\n[模型 2] 训练 ItemCF (Co-occurrence, Based on Train Set)...")
    
    # 为了防止计算量爆炸 (23万商品 x 23万商品)，我们只选取活跃商品进行相似度计算
    # 选取 Top 20000 活跃商品构建相似度矩阵 (加大范围以覆盖更多长尾商品)
    active_items = train_df.groupBy("itemid").count().orderBy(F.desc("count")).limit(20000).select("itemid")
    
    # 过滤数据仅保留活跃商品
    ratings_filtered = train_df.join(active_items, "itemid")
    
    # 自连接计算共现矩阵: (User, ItemA) join (User, ItemB) -> (ItemA, ItemB)
    # 这是一个简化的 ItemCF 实现
    item_pairs = ratings_filtered.alias("t1").join(
        ratings_filtered.alias("t2"),
        F.col("t1.visitorid") == F.col("t2.visitorid")
    ).filter(F.col("t1.itemid") != F.col("t2.itemid")) \
    .groupBy(F.col("t1.itemid").alias("item_a"), F.col("t2.itemid").alias("item_b")) \
    .count() \
    .withColumnRenamed("count", "cooc_count")
    
    # 可以在这里引入余弦相似度公式，demo暂用共现次数代表相似度
    # 每个商品只保留共现次数最高的 Top 5 相似商品
    window_spec_sim = Window.partitionBy("item_a").orderBy(F.desc("cooc_count"))
    item_sim_matrix = item_pairs.withColumn("rank", F.row_number().over(window_spec_sim)) \
        .filter(F.col("rank") <= 5) \
        .drop("rank")
        
    print("ItemCF 相似度矩阵构建完成 (部分展示):")
    item_sim_matrix.show(5)

    # 保存 ItemCF 相似度矩阵 (To HDFS)
    itemcf_out = os.path.join(HDFS_MODEL_BASE, "itemcf_top5")
    print(f"Saving ItemCF model to HDFS: {itemcf_out}")
    item_sim_matrix.write.mode("overwrite").parquet(itemcf_out)
    
    # 同步回本地
    print("Synching ItemCF model to local...")
    cmd = f"hdfs dfs -get -f {itemcf_out} {MODEL_BASE}"
    print(f"Executing: {cmd}")
    subprocess.call(cmd, shell=True)

    # ==========================================================
    # 模型 3️⃣：ALS (Spark MLlib 矩阵分解)
    # 逻辑：隐向量内积，捕捉“啤酒与尿布”这种非显性关联
    # ==========================================================
    print("\n[模型 3] 训练 ALS (Implicit Matrix Factorization, Based on Train Set)...")
    
    # ALS 需要 int 类型的 id，且不能有 null
    # 我们的 visitorid 和 itemid 已经是 int 且在清洗阶段去除了 null
    
    als = ALS(
        maxIter=5, 
        regParam=0.01, 
        userCol="visitorid", 
        itemCol="itemid", 
        ratingCol="total_rating",
        implicitPrefs=True, # 开启隐式反馈模式 (重要！因为我们没有打星，只有行为次数)
        alpha=1.0,
        coldStartStrategy="drop"
    )
    
    model = als.fit(train_df)
    print("ALS 模型训练完成")

    # 保存 ALS 模型 (To HDFS)
    als_out = os.path.join(HDFS_MODEL_BASE, "als_model")
    print(f"Saving ALS model to HDFS: {als_out}")
    model.write().overwrite().save(als_out)

    # 同步回本地
    print("Synching ALS model to local...")
    cmd = f"hdfs dfs -get -f {als_out} {MODEL_BASE}"
    print(f"Executing: {cmd}")
    subprocess.call(cmd, shell=True)

    # ==========================================================
    # 模型 4️⃣：NCF / NeuMF (轻量版，依赖 torch，可选)
    # ==========================================================
    ncf_predict_fn = train_ncf_light(train_df, top_items)



    # ==========================================================
    # 演示：为随机选取的 3 个真实用户生成推荐列表及解释
    # ==========================================================
    print("\n" + "="*30)
    print("🚀 推荐结果演示 & 解释系统")
    print("="*30)
    
    # 随机选 3 个有过购买行为的用户 (这样历史记录包含 transaction，demo 效果更好)
    sample_users = events_scored.filter("event = 'transaction'").select("visitorid").distinct().limit(3).collect()
    sample_user_ids = [row.visitorid for row in sample_users]
    
    for uid in sample_user_ids:
        print(f"\n>>>> 正在分析用户 [VisitorID: {uid}]...")
        
        # 1. 获取用户历史行为 (最近 5 个)
        history = events_scored.filter(F.col("visitorid") == uid) \
            .orderBy(F.desc("timestamp")) \
            .limit(5) \
            .select("itemid", "event") \
            .collect()
            
        history_items = [row.itemid for row in history]
        print(f"👤 用户历史行为 (最近5次): {[(row.itemid, row.event) for row in history]}")
        
        # ------------------------------------------------
        # 推荐 1: Popularity (热度)
        # ------------------------------------------------
        # 简单过滤掉用户看过的
        pop_rec = [item for item in top_items if item not in history_items][:3]
        print(f"🔥 [模型1-热度推荐] 推荐: {format_items_with_category(pop_rec, item_cat_map)}")
        print(f"   💡 原因: 全平台最热销商品，大家都喜欢")

        # ------------------------------------------------
        # 推荐 2: ItemCF (关联)
        # ------------------------------------------------
        # 逻辑：找到用户最近查看的商品 X，查相似度表，看谁和 X 最相似
        # 仅使用历史中最新的那个商品来做演示
        if len(history_items) > 0:
            last_item = history_items[0]
            sim_items = item_sim_matrix.filter(F.col("item_a") == last_item) \
                .orderBy(F.desc("cooc_count")) \
                .limit(3) \
                .collect()
            
            if sim_items:
                recs = [row.item_b for row in sim_items]
                print(f"🔗 [模型2-商品关联] 推荐: {format_items_with_category(recs, item_cat_map)}")
                print(f"   💡 原因: 因为您刚刚浏览了商品 [{last_item}]，购买该商品的人通常也会看这些")
            else:
                print(f"🔗 [模型2-商品关联] 暂无推荐 (该商品未包含在Top20000活跃商品中，属极冷门长尾)")
        else:
            print("🔗 [模型2-商品关联] 无历史记录，无法推荐")

        # ------------------------------------------------
        # 推荐 3: ALS (猜你喜欢)
        # ------------------------------------------------
        # 为该用户生成 Top 3 推荐
        user_df = spark.createDataFrame([(uid,)], ["visitorid"])
        als_recs_df = model.recommendForUserSubset(user_df, 3)
        
        # 解析结果
        # 结果格式: [Row(itemid=123, rating=0.9), ...]
        recs_rows = als_recs_df.collect()
        if recs_rows:
            recs_list = recs_rows[0].recommendations
            rec_ids = [r.itemid for r in recs_list]
            print(f"🧠 [模型3-ALS深度] 推荐: {format_items_with_category(rec_ids, item_cat_map)}")
            print(f"   💡 原因: 综合您的历史喜好，为您精选的“猜你喜欢”")
        else:
            print(f"🧠 [模型3-ALS深度] 无法计算隐向量推荐")

        # ------------------------------------------------
        # 推荐 4: NCF / NeuMF (若 torch 可用)
        # ------------------------------------------------
        if ncf_predict_fn:
            ncf_recs = ncf_predict_fn(uid, top_items, k=3)
            print(f"🔮 [模型4-NCF神经网络] 推荐: {format_items_with_category(ncf_recs, item_cat_map)}")
            print(f"   💡 原因: 神经网络模型预测您对这些商品有高概率感兴趣")
        else:
            print(f"🔮 [模型4-NCF神经网络] 推荐: (模型未训练/缺torch)")



    spark.stop()

if __name__ == "__main__":
    main()
