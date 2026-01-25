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

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.recommendation import ALS


MODEL_BASE = "/home/hduser/桌面/project/model_store_stage4"
HDFS_ROOT = "hdfs://node01:9000"
HDFS_MODEL_BASE = f"{HDFS_ROOT}/user/hduser/project/model_store_stage4_hdfs"
DEEP_SAMPLE_LIMIT = 200_000  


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
        .limit(100) # 取 Top 100 (扩大覆盖范围)
    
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
    # 选取 Top 50000 活跃商品构建相似度矩阵 (加大范围以覆盖更多长尾商品)
    active_items = train_df.groupBy("itemid").count().orderBy(F.desc("count")).limit(50000).select("itemid")
    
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
    # 每个商品只保留共现次数最高的 Top 10 相似商品 (增加覆盖率)
    window_spec_sim = Window.partitionBy("item_a").orderBy(F.desc("cooc_count"))
    item_sim_matrix = item_pairs.withColumn("rank", F.row_number().over(window_spec_sim)) \
        .filter(F.col("rank") <= 10) \
        .drop("rank")
        
    print("ItemCF 相似度矩阵构建完成 (部分展示):")
    item_sim_matrix.show(5)

    # 保存 ItemCF 相似度矩阵 (To HDFS)
    itemcf_out = os.path.join(HDFS_MODEL_BASE, "itemcf_top10")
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
    # 演示：为随机选取的 3 个真实用户生成推荐列表及解释
    # 注意：集群模式下演示部分需要所有节点有相同的Python环境
    # 如果executor节点缺少环境，可以注释此部分，模型已成功保存
    # ==========================================================
    print("\n" + "="*30)
    print("🚀 模型训练完成！")
    print("="*30)
    print("✅ Popularity 模型已保存")
    print("✅ ItemCF 模型已保存")
    print("✅ ALS 模型已保存")
    print("\n模型可以通过 predict_models.py 或 server.py 使用")
    
    # 演示部分（集群模式可能需要所有节点配置相同环境）
    # 如果需要运行演示，请确保所有executor节点都有 /home/hduser/桌面/project/spark_env/bin/python
    """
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
                print(f"🔗 [模型2-商品关联] 暂无推荐 (该商品未包含在Top50000活跃商品中，属极冷门长尾)")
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
    """
    
    spark.stop()

if __name__ == "__main__":
    main()
