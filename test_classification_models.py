#!/usr/bin/env python3
"""
测试逻辑回归和随机森林推荐模型
"""

import sys
from pyspark.sql import SparkSession
from predict_models import PredictorSystem, format_recs

def main():
    # 初始化 Spark
    spark = SparkSession.builder \
        .appName("Test_Classification_Models") \
        .config("spark.driver.memory", "4g") \
        .config("spark.master", "local[*]") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    print("\n" + "="*60)
    print("测试逻辑回归和随机森林推荐模型")
    print("="*60)

    # 初始化系统
    print("\n[1] 初始化推荐系统...")
    system = PredictorSystem(spark)
    
    # 检查模型是否可用
    print(f"\n[2] 模型状态检查:")
    print(f"  - 逻辑回归模型可用: {system.lr_available}")
    print(f"  - 随机森林模型可用: {system.rf_available}")
    print(f"  - 商品特征数据可用: {system.item_features_df is not None}")
    if system.item_features_df:
        print(f"  - 特征数据商品数: {system.item_features_df.count()}")
    
    # 选择一个测试商品
    test_item = system.top_items[0] if system.top_items else 100
    print(f"\n[3] 测试商品: {test_item}")
    
    # 获取商品类目信息
    cat_info = system.cat_map.get(test_item, (None, None))
    print(f"  - 类目ID: {cat_info[0]}")
    print(f"  - 父类目ID: {cat_info[1]}")
    
    # 测试热度推荐（作为基准）
    print("\n[4] 热度推荐 (基准):")
    pop_recs = system.recommend_popularity(k=5, filter_items=[test_item])
    print(f"  结果: {format_recs(pop_recs, system.cat_map)}")
    
    # 测试逻辑回归推荐
    print("\n[5] 逻辑回归推荐:")
    if system.lr_available:
        lr_recs = system.recommend_logistic_regression(test_item, k=5)
        print(f"  结果: {format_recs(lr_recs, system.cat_map)}")
        
        # 检查结果是否与热度推荐相同
        if lr_recs == pop_recs:
            print("  ⚠️  警告: 结果与热度推荐相同！")
        else:
            print("  ✓ 结果与热度推荐不同，模型工作正常")
    else:
        print("  ✗ 逻辑回归模型不可用")
    
    # 测试随机森林推荐
    print("\n[6] 随机森林推荐:")
    if system.rf_available:
        rf_recs = system.recommend_random_forest(test_item, k=5)
        print(f"  结果: {format_recs(rf_recs, system.cat_map)}")
        
        # 检查结果是否与热度推荐相同
        if rf_recs == pop_recs:
            print("  ⚠️  警告: 结果与热度推荐相同！")
        else:
            print("  ✓ 结果与热度推荐不同，模型工作正常")
    else:
        print("  ✗ 随机森林模型不可用")
    
    # 再测试几个不同的商品
    print("\n[7] 测试更多商品:")
    for i, item in enumerate(system.top_items[1:4], 1):
        print(f"\n  测试商品 {i}: {item}")
        
        pop = system.recommend_popularity(k=3, filter_items=[item])
        lr = system.recommend_logistic_regression(item, k=3) if system.lr_available else []
        rf = system.recommend_random_forest(item, k=3) if system.rf_available else []
        
        print(f"    热度: {pop}")
        print(f"    LR:  {lr} {'(同热度)' if lr == pop else '(不同✓)'}")
        print(f"    RF:  {rf} {'(同热度)' if rf == pop else '(不同✓)'}")
    
    print("\n" + "="*60)
    print("测试完成")
    print("="*60 + "\n")
    
    spark.stop()

if __name__ == "__main__":
    main()
