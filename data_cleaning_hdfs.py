#!/usr/bin/env python3
"""
HDFS版Retailrocket数据清洗脚本 - 增强版（显示重复记录）
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_unixtime, when, min, max, current_date, datediff, row_number, monotonically_increasing_id
from pyspark.sql.types import TimestampType
from pyspark.sql.functions import sum as spark_sum
from pyspark.sql.window import Window
import pyspark.sql.functions as fn

def main():
    try:
        print("=" * 60)
        print("Retailrocket数据清洗 - HDFS分布式模式")
        print("=" * 60)
        
        # 1. 初始化Spark会话 - 连接到HDFS
        print("初始化Spark会话（HDFS模式）...")
        spark = SparkSession.builder \
            .appName("RetailrocketDataCleaning-HDFS") \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.hadoop.fs.defaultFS", "hdfs://node01:9000") \
            .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
            .config("spark.driver.memory", "2g") \
            .config("spark.executor.memory", "1g") \
            .getOrCreate()

        # 设置日志级别
        spark.sparkContext.setLogLevel("WARN")

        # 2. 定义HDFS文件路径
        hdfs_base_path = "hdfs://node01:9000/user/hduser/retailrocket"
        
        # 注意：HDFS 中是以目录形式存放 CSV 文件，例如
        # /user/hduser/retailrocket/events/events.csv
        # 因此这里使用目录路径，让 Spark 自动读取目录下所有 CSV 文件
        events_path = f"{hdfs_base_path}/events"
        item_properties_part1_path = f"{hdfs_base_path}/item_properties_part1"
        item_properties_part2_path = f"{hdfs_base_path}/item_properties_part2"
        category_tree_path = f"{hdfs_base_path}/category_tree"

        print(f"HDFS基础路径: {hdfs_base_path}")
        print(f"事件数据路径: {events_path}")

        # 3. 验证HDFS文件可访问性
        print("验证HDFS文件可访问性...")
        try:
            # 尝试列出HDFS目录内容
            fs = spark._jvm.org.apache.hadoop.fs.FileSystem.get(
                spark._jsc.hadoopConfiguration()
            )
            hdfs_path = spark._jvm.org.apache.hadoop.fs.Path(hdfs_base_path)
            if fs.exists(hdfs_path):
                file_statuses = fs.listStatus(hdfs_path)
                print("✅ HDFS目录内容:")
                for status in file_statuses:
                    print(f"  📁 {status.getPath().getName()}")
            else:
                print("❌ HDFS目录不存在")
                return False
        except Exception as e:
            print(f"⚠️  HDFS访问检查失败: {e}")

        # 4. 从HDFS读取CSV文件
        print("步骤1: 从HDFS读取CSV文件...")
        try:
            events_df = spark.read.csv(events_path, header=True, inferSchema=True)
            print(f"✅ 成功从HDFS读取events数据")
            
            item_properties_part1_df = spark.read.csv(item_properties_part1_path, header=True, inferSchema=True)
            item_properties_part2_df = spark.read.csv(item_properties_part2_path, header=True, inferSchema=True)
            category_tree_df = spark.read.csv(category_tree_path, header=True, inferSchema=True)
            
        except Exception as e:
            print(f"❌ HDFS文件读取失败: {e}")
            print("请检查:")
            print("1. Hadoop服务是否启动: start-dfs.sh")
            print("2. 文件是否已上传到HDFS")
            print("3. HDFS路径是否正确")
            spark.stop()
            return False

        # 5. 显示数据概览
        events_count = events_df.count()
        print(f"事件数据行数: {events_count}")
        print("事件数据前3行:")
        events_df.show(3, truncate=False)
        print("事件数据Schema:")
        events_df.printSchema()

        # 6. 数据清洗处理
        print("步骤2: 清洗事件数据...")
        
        # 时间戳转换
        events_cleaned = events_df.withColumn(
            "datetime",
            from_unixtime(col("timestamp") / 1000).cast(TimestampType())
        )

        # 过滤有效事件
        valid_events = ["view", "addtocart", "transaction"]
        events_cleaned = events_cleaned.filter(col("event").isin(valid_events))

        # 数据质量检查
        events_cleaned = events_cleaned.filter(
            col("itemid").isNotNull() & 
            col("visitorid").isNotNull()
        )

        # 7. 数据质量检验
        print("=" * 60)
        print("数据质量检验报告:")
        print("=" * 60)
        
        # 完整性检查
        total_count = events_df.count()
        cleaned_count = events_cleaned.count()
        print(f"数据完整性: {cleaned_count}/{total_count} ({cleaned_count/total_count*100:.2f}%)")
        
        # 事件类型分布验证
        print("事件类型分布验证:")
        event_distribution = events_cleaned.groupBy("event").count().orderBy("count", ascending=False)
        event_distribution.show()
        
        # 时间范围检查
        print("时间范围检查:")
        time_range = events_cleaned.select(
            min("datetime").alias("最早时间"),
            max("datetime").alias("最晚时间")
        )
        time_range.show()
        
        # 计算数据时间跨度
        time_span = events_cleaned.agg(
            datediff(max("datetime"), min("datetime")).alias("数据时间跨度(天)")
        )
        time_span.show()
        
        # 8. 高级数据清洗
        print("步骤3: 高级数据清洗...")
        
        # 记录去重前的数量
        before_deduplication = events_cleaned.count()
        
        # 增强的去重处理 - 显示具体的重复记录 [1,4](@ref)
        print("开始检测重复记录...")
        
        # 方法1: 使用窗口函数识别重复记录 [2,3](@ref)
        # 为数据添加内部行号（稀疏）和展示用行号（连续，1-based）
        events_with_rowid = events_cleaned.withColumn("internal_row_id", monotonically_increasing_id())
        events_with_rowid = events_with_rowid.withColumn(
            "row_num", row_number().over(Window.orderBy("internal_row_id"))
        )
        
        # 定义窗口规范，按所有业务列分区，为重复记录编号（使用内部行号保证稳定顺序）
        window_spec = Window.partitionBy([c for c in events_cleaned.columns]).orderBy("internal_row_id")
        events_with_dup_flag = events_with_rowid.withColumn("dup_rank", row_number().over(window_spec))
        
        # 分离重复记录和唯一记录
        unique_events = events_with_dup_flag.filter(col("dup_rank") == 1).drop("dup_rank", "internal_row_id", "row_num")
        duplicate_events = events_with_dup_flag.filter(col("dup_rank") > 1)
        
        # 统计重复记录数量
        duplicates_removed = duplicate_events.count()
        
        if duplicates_removed > 0:
            print(f"发现 {duplicates_removed} 条重复记录")
            
            # 显示重复记录示例（最多显示3组）
            print("\n" + "=" * 60)
            print("清洗掉的重复数据示例（共显示3组）:")
            print("=" * 60)
            
            # 获取被移除的重复记录样本（dup_rank > 1 的记录）
            duplicate_samples = duplicate_events.limit(3).collect()
            
            # 定义业务列（排除辅助列）
            business_cols = [c for c in events_cleaned.columns]
            
            display_count = 0
            for sample in duplicate_samples:
                if display_count >= 3:
                    break
                
                # 构建查询条件来找到这组重复记录
                condition = None
                for col_name in business_cols:
                    value = sample[col_name]
                    if value is None:
                        if condition is None:
                            condition = col(col_name).isNull()
                        else:
                            condition = condition & col(col_name).isNull()
                    else:
                        if condition is None:
                            condition = (col(col_name) == value)
                        else:
                            condition = condition & (col(col_name) == value)
                
                if condition is not None:
                    # 找到这组重复的所有记录（包括保留的和被移除的）
                    duplicate_group = events_with_dup_flag.filter(condition).orderBy("internal_row_id")
                    group_records = duplicate_group.collect()
                    
                    if len(group_records) > 1:
                        display_count += 1
                        # 获取保留记录和被移除记录的行号
                        retained_row = group_records[0]['row_num']  # 已经是1-based行号
                        removed_row = group_records[1]['row_num']   # 第一个被移除的记录
                        
                        # 获取记录内容（排除辅助列）
                        record_content = dict([
                            (k, v)
                            for k, v in group_records[0].asDict().items()
                            if k not in ['internal_row_id', 'row_num', 'dup_rank']
                        ])
                        
                        print(f"\n【第{display_count}组重复数据】")
                        print(f"  第{retained_row}行与第{removed_row}行数据完全相同，移除第{removed_row}行")
                        print(f"  数据内容: {record_content}")
                        
                        # 如果有更多重复记录，也显示出来
                        if len(group_records) > 2:
                            other_removed_rows = [str(group_records[j]['row_num']) for j in range(2, len(group_records))]
                            print(f"  同样移除的行: 第{', 第'.join(other_removed_rows)}行")
            
            if display_count == 0:
                print("\n  (无法获取重复记录详情)")
            
            print("\n" + "=" * 60)
        else:
            print("未发现重复记录")
        
        # 使用去重后的数据继续处理
        events_cleaned = unique_events
        after_deduplication = events_cleaned.count()
        
        print(f"去重处理: 移除 {duplicates_removed} 条重复记录")
        print(f"去重后数据行数: {after_deduplication}")
        
        # 异常值处理 - 过滤未来时间戳（如果有）[5](@ref)
        events_cleaned = events_cleaned.filter(col("datetime") <= current_date())
        after_time_filter = events_cleaned.count()
        print(f"时间过滤后数据行数: {after_time_filter}")
        
        # 9. 最终数据质量报告
        print("=" * 60)
        print("最终数据质量检验报告:")
        print("=" * 60)
        
        final_count = events_cleaned.count()
        data_retention_rate = (final_count / total_count) * 100
        
        print(f"原始数据总量: {total_count}")
        print(f"最终清洗后数据量: {final_count}")
        print(f"数据保留率: {data_retention_rate:.2f}%")
        print(f"数据清洗率: {100 - data_retention_rate:.2f}%")
        
        # 详细的质量指标
        print("\n详细质量指标:")
        
        # 空值检查
        print("各字段空值统计:")
        for column_name in events_cleaned.columns:
            null_count = events_cleaned.filter(col(column_name).isNull()).count()
            print(f"  {column_name}: {null_count} 个空值")
        
        # 数据完整性统计
        print("\n数据完整性统计:")
        completeness_stats = events_cleaned.select([
            spark_sum(col(c).isNull().cast("int")).alias(f"{c}_null_count") 
            for c in events_cleaned.columns
        ])
        completeness_stats.show()
        
        # 唯一值统计
        unique_visitors = events_cleaned.select("visitorid").distinct().count()
        unique_items = events_cleaned.select("itemid").distinct().count()
        print(f"独立访客数量: {unique_visitors}")
        print(f"独立商品数量: {unique_items}")
        
        # 10. 显示最终清洗结果
        print("清洗后事件数据前5行:")
        events_cleaned.show(5)
        
        # 11. 分布式分析
        print("事件类型最终分布式统计:")
        final_event_stats = events_cleaned.groupBy("event").count().orderBy("count", ascending=False)
        final_event_stats.show()

        # ---------------------------------------------------------
        # 新增: 清洗其他三个数据集
        # ---------------------------------------------------------
        print("=" * 60)
        print("正在清洗其他数据集 (Item Properties & Category Tree)...")
        
        # 清洗 Item Properties Part 1
        print("处理 Item Properties Part 1...")
        item_props1_cleaned = item_properties_part1_df.withColumn(
            "datetime", from_unixtime(col("timestamp") / 1000).cast(TimestampType())
        ).dropDuplicates()
        
        # 清洗 Item Properties Part 2
        print("处理 Item Properties Part 2...")
        item_props2_cleaned = item_properties_part2_df.withColumn(
            "datetime", from_unixtime(col("timestamp") / 1000).cast(TimestampType())
        ).dropDuplicates()
        
        # 清洗 Category Tree
        print("处理 Category Tree...")
        category_tree_cleaned = category_tree_df.dropDuplicates()

        # 12. 保存所有结果到HDFS
        hdfs_output_dir = f"{hdfs_base_path}/cleaned_results"
        print(f"保存清洗结果到HDFS: {hdfs_output_dir}")
        
        # 保存 Events
        print("  - 保存 events_cleaned...")
        events_cleaned.write.mode("overwrite").csv(f"{hdfs_output_dir}/events_cleaned", header=True)
        
        # 保存 Item Properties Part 1
        print("  - 保存 item_properties_part1_cleaned...")
        item_props1_cleaned.write.mode("overwrite").csv(f"{hdfs_output_dir}/item_properties_part1_cleaned", header=True)
        
        # 保存 Item Properties Part 2
        print("  - 保存 item_properties_part2_cleaned...")
        item_props2_cleaned.write.mode("overwrite").csv(f"{hdfs_output_dir}/item_properties_part2_cleaned", header=True)
        
        # 保存 Category Tree
        print("  - 保存 category_tree_cleaned...")
        category_tree_cleaned.write.mode("overwrite").csv(f"{hdfs_output_dir}/category_tree_cleaned", header=True)
        
        # 验证HDFS输出
        try:
            # 重新获取 fs 确保安全
            fs = spark._jvm.org.apache.hadoop.fs.FileSystem.get(spark._jsc.hadoopConfiguration())
            
            datasets = [
                "events_cleaned", 
                "item_properties_part1_cleaned", 
                "item_properties_part2_cleaned", 
                "category_tree_cleaned"
            ]
            
            success_count = 0
            for ds in datasets:
                output_path = spark._jvm.org.apache.hadoop.fs.Path(f"{hdfs_output_dir}/{ds}")
                if fs.exists(output_path):
                    print(f"✅ {ds} 已成功保存")
                    success_count += 1
                else:
                    print(f"❌ {ds} 保存失败")

            if success_count == 4:
                # 保存质量报告
                quality_report = spark.createDataFrame([
                    ("原始数据量", total_count),
                    ("最终数据量", final_count),
                    ("数据保留率", data_retention_rate),
                    ("独立访客数", unique_visitors),
                    ("独立商品数", unique_items),
                    ("重复记录移除数", duplicates_removed)
                ], ["指标", "值"])
                
                quality_report.write.mode("overwrite").csv(
                    f"{hdfs_output_dir}/quality_report", 
                    header=True
                )
                print("✅ 质量报告已保存")
        except Exception as e:
            print(f"⚠️  HDFS输出验证跳过: {e}")

        spark.stop()
        print("🎉 HDFS分布式数据清洗任务完成！")
        print(f"✅ 最终数据质量(Events): {final_count} 条有效记录")
        print(f"✅ 数据保留率(Events): {data_retention_rate:.2f}%")

    except Exception as e:
        print(f"❌ 任务执行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()