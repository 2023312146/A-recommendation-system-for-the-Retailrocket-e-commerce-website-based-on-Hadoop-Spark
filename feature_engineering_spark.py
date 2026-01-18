#!/usr/bin/env python3
"""
Retailrocket 分布式特征工程脚本 (Spark版)
目标: 构建用户特征、商品特征、类目特征及序列特征，为后续推荐算法提供输入。
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import IntegerType, DoubleType, ArrayType, StringType

def main():
    print("=" * 60)
    print("Retailrocket 分布式特征工程 - 启动")
    print("=" * 60)

    # 1. 初始化 Spark 会话
    spark = SparkSession.builder \
        .appName("Retailrocket_FeatureEngineering") \
        .config("spark.hadoop.fs.defaultFS", "hdfs://node01:9000") \
        .enableHiveSupport() \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")

    # 2. 读取已清洗的数据 (Hive 表: events_cleaned)
    # 假设 events_cleaned 已经存在于 HDFS 且 Hive 已映射
    print("读取清洗后的数据...")
    events_df = spark.table("retailrocket.events_cleaned")
    
    # 将时间字符串转换为真正的时间戳对象，方便计算
    events_df = events_df.withColumn("evt_datetime", F.to_timestamp(F.col("datetime_str")))
    events_df.printSchema()

    # ==========================================================
    # 3.1 用户特征 (User Features)
    # ==========================================================
    print("正在构建: 3.1 用户特征 (User Features)...")

    # 基础行为统计: 浏览/加购/购买次数
    user_behavior_stats = events_df.groupBy("visitorid").agg(
        F.count(F.when(F.col("event") == "view", 1)).alias("user_view_count"),
        F.count(F.when(F.col("event") == "addtocart", 1)).alias("user_cart_count"),
        F.count(F.when(F.col("event") == "transaction", 1)).alias("user_buy_count"),
        F.countDistinct(F.to_date("evt_datetime")).alias("active_days"), # 活跃天数
        F.max("evt_datetime").alias("last_interaction_time")             # 最近一次行为时间
    )

    # 计算时间倒数 (Recency Score): 距离现在越近分数越高 (简化处理: 使用数据集中最大时间作为当前时间)
    max_date = events_df.agg(F.max("evt_datetime")).collect()[0][0]
    user_recency = user_behavior_stats.withColumn(
        "days_since_last_interaction", 
        F.datediff(F.lit(max_date), F.col("last_interaction_time"))
    ).drop("last_interaction_time")

    # 行为时间偏好 (Most Active Hour)
    user_hour_pref = events_df.withColumn("hour", F.hour("evt_datetime")) \
        .groupBy("visitorid", "hour").count() \
        .withColumn("rn", F.row_number().over(Window.partitionBy("visitorid").orderBy(F.desc("count")))) \
        .filter(F.col("rn") == 1) \
        .select(F.col("visitorid"), F.col("hour").alias("preferred_hour"))

    # 合并用户特征
    user_features = user_recency.join(user_hour_pref, "visitorid", "left").fillna(0)
    
    # ==========================================================
    # 3.2 商品特征 (Item Features)
    # ==========================================================
    print("正在构建: 3.2 商品特征 (Item Features)...")

    # 商品热度统计
    item_stats = events_df.groupBy("itemid").agg(
        F.count(F.when(F.col("event") == "view", 1)).alias("item_view_count"),
        F.count(F.when(F.col("event") == "addtocart", 1)).alias("item_cart_count"),
        F.count(F.when(F.col("event") == "transaction", 1)).alias("item_buy_count")
    )

    # 计算商品转化率 (Buy / View)
    item_features = item_stats.withColumn(
        "item_conversion_rate", 
        F.when(F.col("item_view_count") > 0, F.col("item_buy_count") / F.col("item_view_count")).otherwise(0.0)
    )

    # 关联商品属性 (Category ID)
    # 从 Hive 视图 item_properties_view 读取 'categoryid'
    item_props = spark.table("retailrocket.item_properties_view") \
        .filter(F.col("property") == "categoryid") \
        .select(F.col("itemid"), F.col("value").cast(IntegerType()).alias("categoryid")) \
        .dropDuplicates(["itemid"]) # 一个商品可能只有唯一的主类目

    # 关联属性
    item_features_final = item_features.join(item_props, "itemid", "left").fillna(-1, subset=["categoryid"])

    # ==========================================================
    # 3.3 类目结构特征 (Category Features)
    # ==========================================================
    print("正在构建: 3.3 类目结构特征 (Category Features)...")
    
    cat_tree_df = spark.table("retailrocket.category_tree_raw")
    
    # 统计每个父类目有多少个直接子类目
    parent_stats = cat_tree_df.groupBy("parentid").agg(F.count("categoryid").alias("num_children")) \
        .withColumnRenamed("parentid", "categoryid") # 重命名以便Join

    # 为了简单起见，这里只关联父ID信息 (深度计算通常需要递归，这里仅做单层)
    category_features = cat_tree_df.select(
        F.col("categoryid"), 
        F.col("parentid").alias("parent_category_id")
    ).join(parent_stats, "categoryid", "left").fillna(0, subset=["num_children"])

    # ==========================================================
    # 3.4 & 3.5 序列特征 (Sequence Features) - 核心部分
    # ==========================================================
    print("正在构建: 3.4 & 3.5 序列特征 (Sequence / Interaction Features)...")

    # 1. 行为权重映射
    events_weighted = events_df.withColumn(
        "behavior_weight",
        F.when(F.col("event") == "view", 1)
        .when(F.col("event") == "addtocart", 3)
        .when(F.col("event") == "transaction", 5)
        .otherwise(1)
    )

    # 2. 构建时序窗口，按用户分组，按时间排序
    window_user_time = Window.partitionBy("visitorid").orderBy("evt_datetime")

    # 3. 生成序列
    # collect_list 会收集窗口内的所有元素，我们这里需要收集最近 50 次
    # 由于 Spark SQL 标准窗口不容易做 "Limit 50", 我们先收集全部再处理，或者在后续建模时截断
    # 这里我们生成字符串格式的序列，方便存储
    
    # 为了效率，我们先聚合
    # 注意：collect_list 不保证顺序，必须先 sort
    # 更好的方式是使用 collect_list over window (ordered)
    
    # 构造 struct 方便一起排序
    grouped_seq = events_weighted.withColumn(
        "event_struct", 
        F.struct("evt_datetime", "itemid", "event", "behavior_weight")
    ).groupBy("visitorid").agg(
        F.sort_array(F.collect_list("event_struct")).alias("sorted_events")
    )
    
    # 提取最近 50 次的 ItemID 序列、Event序列、和时间间隔序列
    # UDF: 处理序列逻辑
    def extract_sequences(events_list, max_len=50):
        if not events_list:
            return None, None, None
        
        # 取最后 max_len 个 (最近的)
        recent_events = events_list[-max_len:]
        
        item_seq = [e.itemid for e in recent_events]
        event_type_seq = [e.event for e in recent_events]
        
        # 计算时间间隔 (秒) - 简单的 Time Delta
        time_seq = []
        prev_time = None
        for i, e in enumerate(recent_events):
            curr_time = e.evt_datetime
            if prev_time is None:
                time_seq.append(0) # 序列起点
            else:
                # 简单算秒差
                delta = (curr_time - prev_time).total_seconds()
                time_seq.append(int(delta))
            prev_time = curr_time
            
        return item_seq, event_type_seq, time_seq

    # 注册Schema用于UDF
    from pyspark.sql.types import StructType, StructField
    
    seq_schema = StructType([
        StructField("item_seq", ArrayType(IntegerType()), True),
        StructField("event_type_seq", ArrayType(StringType()), True),
        StructField("time_delta_seq", ArrayType(IntegerType()), True)
    ])

    extract_seq_udf = F.udf(extract_sequences, seq_schema)

    sequence_features = grouped_seq.withColumn(
        "seq_data", extract_seq_udf(F.col("sorted_events"), F.lit(50))
    ).select(
        "visitorid",
        F.col("seq_data.item_seq").alias("recent_50_items"),
        F.col("seq_data.event_type_seq").alias("recent_50_events"),
        F.col("seq_data.time_delta_seq").alias("recent_50_timedeltas")
    )

    # ==========================================================
    # 4. 保存结果到 HDFS (Parquet 格式，更利于模型读取)
    # ==========================================================
    output_base = "hdfs://node01:9000/user/hduser/retailrocket/features"
    print(f"保存特征工程结果至: {output_base}")

    # 保存用户特征
    print("保存表 1: user_features...")
    user_features.write.mode("overwrite").parquet(f"{output_base}/user_features")
    
    # 保存商品特征
    print("保存表 2: item_features...")
    item_features_final.write.mode("overwrite").parquet(f"{output_base}/item_features")
    
    # 保存序列特征
    print("保存表 3: sequence_features (用户交互序列)...")
    sequence_features.write.mode("overwrite").parquet(f"{output_base}/sequence_features")
    
    # 保存类目特征
    print("保存表 4: category_features...")
    category_features.write.mode("overwrite").parquet(f"{output_base}/category_features")

    print("=" * 60)
    print("✅ 分布式特征工程任务完成！")
    print("生成了四个主要的特征宽表 (Parquet格式).")
    print("=" * 60)
    
    spark.stop()

if __name__ == "__main__":
    main()
