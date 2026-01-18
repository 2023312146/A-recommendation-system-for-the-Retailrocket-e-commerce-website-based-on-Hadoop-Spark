#!/usr/bin/env python3
"""
针对Java 8的Spark配置优化
"""

import os
import sys

def test_java8_spark():
    print("=" * 60)
    print("Java 8 + Spark 兼容性测试")
    print("=" * 60)
    
    # 显示当前Java环境
    print(f"JAVA_HOME: {os.getenv('JAVA_HOME', '未设置')}")
    
    # 设置针对Java 8的优化配置
    os.environ['PYSPARK_SUBMIT_ARGS'] = '--driver-memory 2g pyspark-shell'
    os.environ['PYSPARK_PYTHON'] = sys.executable
    
    try:
        from pyspark.sql import SparkSession
        from pyspark import SparkConf
        
        print("创建针对Java 8的Spark配置...")
        
        # 针对Java 8的优化配置
        conf = SparkConf().setAll([
            ('spark.master', 'local[2]'),
            ('spark.app.name', 'Java8CompatibilityTest'),
            ('spark.driver.memory', '1g'),
            ('spark.executor.memory', '1g'),
            ('spark.sql.adaptive.enabled', 'false'),  # 关闭自适应查询
            ('spark.sql.adaptive.coalescePartitions.enabled', 'false'),
            ('spark.serializer', 'org.apache.spark.serializer.KryoSerializer'),
            ('spark.driver.extraJavaOptions', 
             '-XX:+UseG1GC -XX:MaxGCPauseMillis=100 -Duser.timezone=UTC'),
            ('spark.sql.legacy.timeParserPolicy', 'LEGACY'),
            ('spark.sql.parquet.int96RebaseModeInWrite', 'LEGACY'),  # 兼容性设置
            ('spark.sql.parquet.int96RebaseModeInRead', 'LEGACY'),
            ('spark.sql.parquet.datetimeRebaseModeInWrite', 'LEGACY'),
            ('spark.sql.parquet.datetimeRebaseModeInRead', 'LEGACY')
        ])
        
        print("尝试创建Spark会话...")
        spark = SparkSession.builder \
            .config(conf=conf) \
            .getOrCreate()
        
        print("✅ Spark会话创建成功！")
        
        # 简单功能测试
        print("进行基本功能测试...")
        sc = spark.sparkContext
        
        # 测试1: RDD操作
        data = [1, 2, 3, 4, 5]
        rdd = sc.parallelize(data)
        result = rdd.sum()
        print(f"✅ RDD计算测试: {data} 的和 = {result}")
        
        # 测试2: DataFrame操作
        from pyspark.sql import Row
        df_data = [Row(name="Alice", age=25), Row(name="Bob", age=30)]
        df = spark.createDataFrame(df_data)
        print("✅ DataFrame创建成功")
        df.show()
        
        # 测试3: SQL操作
        df.createOrReplaceTempView("people")
        sql_result = spark.sql("SELECT COUNT(*) as count FROM people").collect()
        print(f"✅ SQL查询测试: 记录数 = {sql_result[0]['count']}")
        
        spark.stop()
        print("✅ Spark正常关闭")
        
        return True
        
    except Exception as e:
        print(f"❌ 错误详情: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_java8_spark()
    if success:
        print("\n🎉 Java 8 + Spark 兼容性测试通过！")
        print("现在可以运行您的数据清洗脚本了")
    else:
        print("\n💥 测试失败，需要进一步调试")
