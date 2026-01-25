#!/usr/bin/env python3
"""
Transformer 推荐模型评估代码
- 加载保存的 checkpoint
- 使用与训练时相同的评估策略（Leave-One-Out）
- 确保评估集与训练时划分一致
"""

import os
import torch
import numpy as np
import pickle
from collections import defaultdict
from train_transformer_recsys import SASRec, SASRecDataset, Config
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

def load_checkpoint(path, device):
    """加载模型检查点"""
    ckpt = torch.load(path, map_location=device)
    return ckpt

def build_evaluation_datasets(spark, events_path, item2idx, config):
    """
    使用与训练时完全相同的数据处理逻辑构建评估数据集
    """
    # 1. 加载数据
    print(f"Reading data from: {events_path}")
    events_df = spark.read.csv(events_path, header=True, inferSchema=True)
    
    # 2. 数据清洗 - 与训练时完全一致
    events_df = events_df.filter(F.col("event").isin(["view", "addtocart", "transaction"]))
    
    # 3. 过滤活跃用户
    user_counts = events_df.groupBy("visitorid").count()
    active_users = user_counts.filter(F.col("count") >= config.MIN_SEQ_LEN)
    events_filtered = events_df.join(active_users, "visitorid", "inner")
    
    # 4. 构建序列
    events_rdd = events_filtered.select("visitorid", "itemid", "timestamp").rdd \
        .map(lambda r: (r[0], (r[1], r[2]))) \
        .groupByKey() \
        .mapValues(lambda x: sorted(list(x), key=lambda y: y[1])) \
        .mapValues(lambda x: [item for item, time in x])
    
    # 5. 收集到Driver
    all_user_seqs = events_rdd.collectAsMap()
    
    # 6. 转换为索引序列
    dataset_seqs = []
    for uid, seq in all_user_seqs.items():
        idx_seq = []
        for i in seq:
            if i in item2idx:
                idx_seq.append(item2idx[i])
            else:
                # 如果item不在训练词汇表中，跳过
                # 在真实场景中，这可能意味着新物品
                continue
        
        if len(idx_seq) >= config.MIN_SEQ_LEN:
            # 注意：这里我们不截断序列，保持原始长度
            dataset_seqs.append(idx_seq)
    
    return dataset_seqs

def evaluate_model(model, val_dataset, item_num, device, k=10, num_users=None, batch_size=128):
    """
    评估模型性能
    """
    model.eval()
    
    # 确定要评估的用户数量
    eval_indices = list(range(len(val_dataset)))
    if num_users and num_users < len(eval_indices):
        import random
        random.seed(42)
        eval_indices = random.sample(eval_indices, num_users)
    
    print(f"Evaluating on {len(eval_indices)} users...")
    
    # 评估指标
    hits_at_k = []
    ndcgs_at_k = []
    mrrs_at_k = []
    
    with torch.no_grad():
        for i, idx in enumerate(eval_indices):
            if (i + 1) % 100 == 0:
                print(f"Processing user {i+1}/{len(eval_indices)}...")
            
            input_ids, gt_item = val_dataset[idx]
            input_ids = input_ids.unsqueeze(0).to(device)
            gt_item = gt_item.item()
            
            # 获取模型预测
            # 这里我们评估top-100候选物品
            candidate_items = np.random.randint(1, item_num + 1, 100).tolist()
            candidate_items = list(set(candidate_items + [gt_item]))
            
            scores = model.predict(input_ids, candidate_items)
            scores = scores.cpu().detach().numpy()[0]
            
            # 排序
            sorted_indices = np.argsort(scores)[::-1]
            ranked_items = [candidate_items[idx] for idx in sorted_indices]
            
            # 计算指标
            if gt_item in ranked_items[:k]:
                hits_at_k.append(1)
                
                # 计算NDCG@K
                rank = ranked_items.index(gt_item) + 1
                ndcg = 1.0 / np.log2(rank + 1)
                ndcgs_at_k.append(ndcg)
                
                # 计算MRR@K
                mrr = 1.0 / rank
                mrrs_at_k.append(mrr)
            else:
                hits_at_k.append(0)
                ndcgs_at_k.append(0)
                mrrs_at_k.append(0)
    
    # 计算平均指标
    avg_hit = np.mean(hits_at_k) if hits_at_k else 0
    avg_ndcg = np.mean(ndcgs_at_k) if ndcgs_at_k else 0
    avg_mrr = np.mean(mrrs_at_k) if mrrs_at_k else 0
    
    return {
        f'Hit@{k}': avg_hit,
        f'NDCG@{k}': avg_ndcg,
        f'MRR@{k}': avg_mrr,
        'num_users': len(eval_indices)
    }

def evaluate_test_set(model, test_dataset, item_num, device, k=10, num_users=None):
    """
    评估测试集（使用最后一个item作为ground truth）
    这是序列推荐的标准测试方式
    """
    model.eval()
    
    # 确定要评估的用户数量
    eval_indices = list(range(len(test_dataset)))
    if num_users and num_users < len(eval_indices):
        import random
        random.seed(42)
        eval_indices = random.sample(eval_indices, num_users)
    
    print(f"Evaluating test set on {len(eval_indices)} users...")
    
    # 评估指标
    hits_at_k = []
    ndcgs_at_k = []
    mrrs_at_k = []
    
    with torch.no_grad():
        for i, idx in enumerate(eval_indices):
            if (i + 1) % 100 == 0:
                print(f"Processing test user {i+1}/{len(eval_indices)}...")
            
            # 注意：测试模式使用最后一个item作为ground truth
            input_ids, gt_item = test_dataset[idx]
            input_ids = input_ids.unsqueeze(0).to(device)
            gt_item = gt_item.item()
            
            # 为每个用户采样100个负样本 + 1个正样本
            candidate_items = np.random.randint(1, item_num + 1, 100).tolist()
            candidate_items = list(set(candidate_items + [gt_item]))
            
            scores = model.predict(input_ids, candidate_items)
            scores = scores.cpu().detach().numpy()[0]
            
            # 排序
            sorted_indices = np.argsort(scores)[::-1]
            ranked_items = [candidate_items[idx] for idx in sorted_indices]
            
            # 计算指标
            if gt_item in ranked_items[:k]:
                hits_at_k.append(1)
                
                # 计算NDCG@K
                rank = ranked_items.index(gt_item) + 1
                ndcg = 1.0 / np.log2(rank + 1)
                ndcgs_at_k.append(ndcg)
                
                # 计算MRR@K
                mrr = 1.0 / rank
                mrrs_at_k.append(mrr)
            else:
                hits_at_k.append(0)
                ndcgs_at_k.append(0)
                mrrs_at_k.append(0)
    
    # 计算平均指标
    avg_hit = np.mean(hits_at_k) if hits_at_k else 0
    avg_ndcg = np.mean(ndcgs_at_k) if ndcgs_at_k else 0
    avg_mrr = np.mean(mrrs_at_k) if mrrs_at_k else 0
    
    return {
        f'Test_Hit@{k}': avg_hit,
        f'Test_NDCG@{k}': avg_ndcg,
        f'Test_MRR@{k}': avg_mrr,
        'num_test_users': len(eval_indices)
    }

def main():
    import argparse
    parser = argparse.ArgumentParser(description='评估Transformer推荐模型')
    parser.add_argument('--ckpt_path', type=str, default='model_store_transformer/transformer_model.pt',
                        help='模型检查点路径')
    parser.add_argument('--data_path', type=str, default='hdfs://node01:9000/user/hduser/retailrocket/cleaned_results/events_cleaned',
                        help='HDFS数据路径')
    parser.add_argument('--k', type=int, default=10, help='评估的K值（top-K）')
    parser.add_argument('--num_val_users', type=int, default=1000, help='验证集用户数量')
    parser.add_argument('--num_test_users', type=int, default=1000, help='测试集用户数量')
    parser.add_argument('--batch_size', type=int, default=128, help='批大小')
    args = parser.parse_args()
    
    # 1. 加载配置和设备
    config = Config()
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. 加载模型检查点
    print(f"Loading checkpoint from {args.ckpt_path}...")
    checkpoint = load_checkpoint(args.ckpt_path, device)
    
    item2idx = checkpoint['item2idx']
    idx2item = checkpoint['idx2item']
    item_num = len(item2idx)
    
    print(f"Loaded model with:")
    print(f"  - Vocabulary size: {item_num}")
    print(f"  - Config: {checkpoint['config']}")
    
    # 3. 初始化Spark会话
    print("Initializing Spark session...")
    spark = SparkSession.builder \
        .appName("Transformer_Evaluation") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    
    try:
        # 4. 使用与训练时相同的数据处理逻辑构建数据集
        print("Building evaluation datasets...")
        dataset_seqs = build_evaluation_datasets(spark, args.data_path, item2idx, config)
        print(f"Built {len(dataset_seqs)} user sequences for evaluation")
        
        # 5. 构建数据集
        # 注意：这里我们使用与训练时相同的划分逻辑
        # - 验证集：使用倒数第二个item作为ground truth
        # - 测试集：使用最后一个item作为ground truth
        val_dataset = SASRecDataset(dataset_seqs, config.MAX_SEQ_LEN, item_num, mode='val')
        test_dataset = SASRecDataset(dataset_seqs, config.MAX_SEQ_LEN, item_num, mode='test')
        
        print(f"Validation set size: {len(val_dataset)}")
        print(f"Test set size: {len(test_dataset)}")
        
        # 6. 初始化模型
        print("Initializing model...")
        model = SASRec(item_num, config).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # 7. 评估验证集
        print("\n" + "="*50)
        print("评估验证集 (使用倒数第二个item作为ground truth)")
        print("="*50)
        val_metrics = evaluate_model(model, val_dataset, item_num, device, 
                                     k=args.k, num_users=args.num_val_users)
        
        for metric, value in val_metrics.items():
            if metric != 'num_users':
                print(f"{metric}: {value:.4f}")
        
        # 8. 评估测试集
        print("\n" + "="*50)
        print("评估测试集 (使用最后一个item作为ground truth)")
        print("="*50)
        test_metrics = evaluate_test_set(model, test_dataset, item_num, device, 
                                         k=args.k, num_users=args.num_test_users)
        
        for metric, value in test_metrics.items():
            if not metric.startswith('num_'):
                print(f"{metric}: {value:.4f}")
        
        # 9. 演示预测
        print("\n" + "="*50)
        print("演示预测 (随机选择5个用户)")
        print("="*50)
        
        demo_indices = np.random.choice(len(test_dataset), min(5, len(test_dataset)), replace=False)
        for i, idx in enumerate(demo_indices):
            input_ids, gt_item = test_dataset[idx]
            input_ids = input_ids.unsqueeze(0).to(device)
            gt_item = gt_item.item()
            
            # 采样候选物品
            candidate_items = np.random.randint(1, item_num + 1, 20).tolist()
            candidate_items = list(set(candidate_items + [gt_item]))
            
            # 预测
            scores = model.predict(input_ids, candidate_items)
            scores = scores.cpu().detach().numpy()[0]
            
            # 排序
            sorted_indices = np.argsort(scores)[::-1]
            top_k = sorted_indices[:3]
            
            print(f"\n用户 {i+1}:")
            print(f"  输入序列 (最近5个物品): {[idx2item.get(idx, 0) for idx in input_ids[0].tolist() if idx != 0][-5:]}")
            print(f"  真实的下一个物品: {idx2item.get(gt_item, '未知')}")
            print(f"  Top-3 预测:")
            for rank, cand_idx in enumerate(top_k):
                item_id = candidate_items[cand_idx]
                score = scores[cand_idx]
                is_hit = "🎯" if item_id == gt_item else ""
                print(f"    {rank+1}. 物品 {idx2item.get(item_id, '未知')} (分数: {score:.4f}) {is_hit}")
    
    finally:
        # 10. 关闭Spark会话
        spark.stop()
        print("\nSpark session closed.")

if __name__ == '__main__':
    main()