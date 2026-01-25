#!/usr/bin/env python3
"""
Retailrocket Transformer 推荐模型 (SASRec)
------------------------------------------------------------------
这是一个基于 Self-Attention 的序列推荐模型训练脚本。
架构参考: SASRec (Self-Attentive Sequential Recommendation)
目标: 训练一个"完美"的深度学习模型，能够捕捉用户长期的序列兴趣。

特性:
- 使用 Spark 进行大规模数据的预处理和序列化
- 使用 PyTorch 实现 Transformer 核心架构
- 采用 Leave-One-Out 策略划分 Train/Val/Test (序列推荐标准)
- HDFS 模型存储
"""

import os
import shutil
import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ==========================================
# 1. 超参数配置 (Hyperparameters)
# ==========================================
class Config:
    # 数据路径
    HDFS_ROOT = "hdfs://node01:9000"
    EVENTS_PATH = f"{HDFS_ROOT}/user/hduser/retailrocket/cleaned_results/events_cleaned"
    MODEL_SAVE_PATH = "/home/hduser/桌面/project/model_store_transformer"
    HDFS_SAVE_PATH = f"{HDFS_ROOT}/user/hduser/project/model_store_transformer_hdfs"
    
    # 序列配置
    MAX_SEQ_LEN = 50       # 只看最近50次行为
    MIN_SEQ_LEN = 5        # 过滤掉行为少于5次的用户
    
    # 模型配置
    HIDDEN_UNITS = 64      # 增大容量 (50 -> 64)
    NUM_BLOCKS = 3         # 加深网络 (2 -> 3)
    NUM_HEADS = 4          # 增加注意力头 (2 -> 4)
    DROPOUT_RATE = 0.5     # 保持高 Dropout 抑制过拟合
    L2_EMB = 1e-4          # 保持 L2 正则
    
    # 训练配置
    BATCH_SIZE = 128
    LR = 0.001
    EPOCHS = 10            # 显著增加训练轮数 (10 -> 50)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

config = Config()

# ==========================================
# 2. PyTorch Dataset定义
# ==========================================
class SASRecDataset(Dataset):
    def __init__(self, user_seqs, max_len, item_num, mode='train'):
        """
        mode: 'train', 'val', 'test'
        """
        self.user_seqs = user_seqs
        self.max_len = max_len
        self.item_num = item_num
        self.mode = mode

    def __len__(self):
        return len(self.user_seqs)

    def __getitem__(self, index):
        seq = self.user_seqs[index]
        
        input_ids = seq[:-1]
        target_pos = seq[1:]
        
        # 截断或填充
        # Train: [1, 2, 3] -> Input: [1, 2], Target: [2, 3]
        # Val/Test: Use full sequence up to split point
        
        if self.mode == 'train':
            # 使用倒数第2个之前的所有数据作为训练序列
            # Leave-one-out: Test=Last, Val=SecondLast, Train=Rest
            # 这里为了简单，Train阶段我们使用除去最后2个item的序列进行滑动窗口训练
            train_seq = seq[:-2] 
            
            if len(train_seq) == 0:
                # 序列太短，补pad
                input_ids = [0] * self.max_len
                target_pos = [0] * self.max_len
                input_len = 0
            else:
                input_ids = train_seq[:-1]
                target_pos = train_seq[1:]
                
                pad_len = self.max_len - len(input_ids)
                input_ids = [0] * pad_len + input_ids
                target_pos = [0] * pad_len + target_pos
                input_ids = input_ids[-self.max_len:]
                target_pos = target_pos[-self.max_len:]
            
            return torch.tensor(input_ids, dtype=torch.long), \
                   torch.tensor(target_pos, dtype=torch.long)
        
        elif self.mode == 'val':
            # 验证: Input = [:-2], Target = [-2] (倒数第二个是验证集GT)
            input_seq = seq[:-2]
            ground_truth = seq[-2]
            
            pad_len = self.max_len - len(input_seq)
            input_ids = [0] * pad_len + input_seq
            input_ids = input_ids[-self.max_len:]
            
            return torch.tensor(input_ids, dtype=torch.long), \
                   torch.tensor(ground_truth, dtype=torch.long)
                   
        else: # test
            # 测试: Input = [:-1], Target = [-1] (最后一个是测试集GT)
            input_seq = seq[:-1]
            ground_truth = seq[-1]
            
            pad_len = self.max_len - len(input_seq)
            input_ids = [0] * pad_len + input_seq
            input_ids = input_ids[-self.max_len:]
            
            return torch.tensor(input_ids, dtype=torch.long), \
                   torch.tensor(ground_truth, dtype=torch.long)

# ==========================================
# 3. Transformer 模型架构 (SASRec)
# ==========================================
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

class SASRec(nn.Module):
    def __init__(self, item_num, args):
        super(SASRec, self).__init__()
        self.item_num = item_num
        self.dev = args.DEVICE
        
        # Embeddings
        self.item_emb = nn.Embedding(item_num + 1, args.HIDDEN_UNITS, padding_idx=0) # 0 is padding
        self.pos_emb = nn.Embedding(args.MAX_SEQ_LEN, args.HIDDEN_UNITS)
        self.emb_dropout = nn.Dropout(p=args.DROPOUT_RATE)

        # Transformer Blocks
        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()

        self.last_layernorm = nn.LayerNorm(args.HIDDEN_UNITS, eps=1e-8)

        for _ in range(args.NUM_BLOCKS):
            new_attn_layernorm = nn.LayerNorm(args.HIDDEN_UNITS, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = nn.MultiheadAttention(args.HIDDEN_UNITS, args.NUM_HEADS, args.DROPOUT_RATE)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = nn.LayerNorm(args.HIDDEN_UNITS, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.HIDDEN_UNITS, args.DROPOUT_RATE)
            self.forward_layers.append(new_fwd_layer)

    def log2feats(self, log_seqs):
        # log_seqs: (batch_size, max_seq_len)
        seqs = self.item_emb(torch.tensor(log_seqs, dtype=torch.long, device=self.dev))
        seqs *= self.item_emb.embedding_dim ** 0.5
        
        positions = np.tile(np.array(range(log_seqs.shape[1])), [log_seqs.shape[0], 1])
        seqs += self.pos_emb(torch.tensor(positions, dtype=torch.long, device=self.dev))
        seqs = self.emb_dropout(seqs)

        # Generate Attention Mask (Causality)
        # timeline_mask: True where padded
        timeline_mask = (torch.tensor(log_seqs == 0, dtype=torch.bool, device=self.dev))
        seqs *= ~timeline_mask.unsqueeze(-1) # broadcast in last dim

        # attn_mask: Prevent looking at future
        tl = seqs.shape[1]
        attn_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))

        for i in range(len(self.attention_layers)):
            # Self Attention
            Q = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](Q.transpose(0, 1), Q.transpose(0, 1), Q.transpose(0, 1), attn_mask=attn_mask)
            seqs = Q + mha_outputs.transpose(0, 1)

            # Point-wise Feed Forward
            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs *= ~timeline_mask.unsqueeze(-1)

        log_feats = self.last_layernorm(seqs) 
        return log_feats

    def forward(self, user_seqs, pos_seqs):
        # Training Phase
        log_feats = self.log2feats(user_seqs) # (batch, seq_len, dim)
        
        pos_embs = self.item_emb(torch.tensor(pos_seqs, dtype=torch.long, device=self.dev)) # (batch, seq_len, dim)

        # Cosine Similarity -> Logits
        # (batch, seq_len, dim) * (batch, seq_len, dim) -> (batch, seq_len)
        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        
        # Here we only calculate Positive Logits for simplicity in this demo loop
        # A full implementation would calculate negative logits as well for BCE Loss or CrossEntropy
        return pos_logits

    def predict(self, user_seqs, item_indices):
        # Prediction Phase
        log_feats = self.log2feats(user_seqs) # (batch, seq_len, dim)
        
        # Take the embedding of the last item in sequence
        final_feat = log_feats[:, -1, :] # (batch, dim)
        
        item_embs = self.item_emb(torch.tensor(item_indices, dtype=torch.long, device=self.dev)) # (num_items, dim)
        
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)
        return logits


# ==========================================
# 4. 主流程
# ==========================================
def main():
    print("="*60)
    print("🚀 Transformer 推荐模型训练流程启动")
    print("="*60)
    
    # Init Spark
    spark = SparkSession.builder \
        .appName("Retailrocket_Transformer_Cluster") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    # 1. 加载数据
    print(f"Reading data from: {config.EVENTS_PATH}")
    events_df = spark.read.csv(config.EVENTS_PATH, header=True, inferSchema=True)
    
    # 2. 数据清洗和序列构建
    # 仅保留 'view', 'addtocart', 'transaction'
    events_df = events_df.filter(F.col("event").isin(["view", "addtocart", "transaction"]))
    
    # 按照 visitorid 分组，按 timestamp 排序，收集 itemid 列表
    # 限制每行数据量
    print("Building sequences...")
    
    # 转为 Pandas 前先做聚合，减少Driver压力
    # 过滤掉极少交互的用户 (Sequnece Length < 5)
    user_counts = events_df.groupBy("visitorid").count()
    active_users = user_counts.filter(F.col("count") >= config.MIN_SEQ_LEN)
    
    events_filtered = events_df.join(active_users, "visitorid", "inner")
    
    # Window function to collect list
    # Spark collect_list does not guarantee order, so we user sort within group
    # Alternately, we can collect to RDD and map
    events_rdd = events_filtered.select("visitorid", "itemid", "timestamp").rdd \
        .map(lambda r: (r[0], (r[1], r[2]))) \
        .groupByKey() \
        .mapValues(lambda x: sorted(list(x), key=lambda y: y[1])) \
        .mapValues(lambda x: [item for item, time in x])
        
    # Collect to Driver (Assuming memory is enough for compacted integer sequences)
    # 1.4M users * 50 int = ~280MB. Safe.
    print("Collecting sequences to Driver...")
    start_time = time.time()
    all_user_seqs = events_rdd.collectAsMap()
    print(f"Collected {len(all_user_seqs)} users in {time.time()-start_time:.2f}s")
    
    # 3. 构建 item id 映射
    # itemid is distinct int, we need to map them to 1...N (0 is padding)
    print("Building vocabulary...")
    all_items = set()
    for seq in all_user_seqs.values():
        for item in seq:
            all_items.add(item)
    
    item_list = sorted(list(all_items))
    item2idx = {item: i+1 for i, item in enumerate(item_list)}
    idx2item = {i+1: item for i, item in enumerate(item_list)}
    item_num = len(item_list)
    print(f"Vocabulary Size: {item_num}")
    
    # 4. 转换所有序列为 index
    dataset_seqs = []
    for uid, seq in all_user_seqs.items():
        # Map to index and truncate if necessary (keep recent interactions)
        idx_seq = [item2idx[i] for i in seq]
        dataset_seqs.append(idx_seq)
        
    # 5. 构建 PyTorch Datasets
    print("Splitting datasets (Leave-One-Out)...")
    train_dataset = SASRecDataset(dataset_seqs, config.MAX_SEQ_LEN, item_num, mode='train')
    val_dataset = SASRecDataset(dataset_seqs, config.MAX_SEQ_LEN, item_num, mode='val')
    # Use a subset for validation/testing speed in this demo
    # val_dataset = torch.utils.data.Subset(val_dataset, range(0, len(val_dataset), 10))
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    # 6. 模型初始化
    print(f"Initializing Transformer Model (Hidden={config.HIDDEN_UNITS}, Blocks={config.NUM_BLOCKS})...")
    model = SASRec(item_num, config).to(config.DEVICE)
    
    # Loss & Optimizer
    # Binary Cross Entropy Loss (treating target as positive, random samples as negative)
    # For simplicity in this script, we implement a simplified loss: CrossEntropy over all items 
    # (Computationally heavy for 200k items, so we usually use Negative Sampling).
    # Here we use Negative Sampling manually inside loop.
    bce_criterion = nn.BCEWithLogitsLoss() 
    # Fix: 加入 weight_decay 参数以启用 L2 正则化
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR, betas=(0.9, 0.98), weight_decay=config.L2_EMB)
    
    # 动态学习率调度器: 当验证集 Loss 不再下降时，降低学习率
    print("Initializing ReduceLROnPlateau Scheduler...")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # 7. 训练循环
    print("Start Training...")
    best_loss = float('inf')
    
    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0
        step = 0
        
        for input_ids, target_pos in train_loader:
            input_ids = input_ids.numpy() # (Batch, Seq)
            target_pos = target_pos.numpy()
            
            # Negative Sampling: For each positive, sample 1 negative
            target_neg = np.random.randint(1, item_num + 1, size=target_pos.shape)
            
            # Convert to Tensor
            input_ids_t = torch.tensor(input_ids, device=config.DEVICE, dtype=torch.long)
            target_pos_t = torch.tensor(target_pos, device=config.DEVICE, dtype=torch.long)
            target_neg_t = torch.tensor(target_neg, device=config.DEVICE, dtype=torch.long)
            
            optimizer.zero_grad()
            
            # Forward
            # Pos logits
            pos_logits = model(input_ids_t, target_pos_t) # (Batch, Seq)
            # Neg logits
            neg_logits = model(input_ids_t, target_neg_t) # (Batch, Seq)
            
            # Labels
            pos_labels = torch.ones(pos_logits.shape, device=config.DEVICE)
            neg_labels = torch.zeros(neg_logits.shape, device=config.DEVICE)
            
            # Mask padding (0)
            # target_pos where 0 should be ignored in loss
            mask = (target_pos_t != 0)
            
            loss = bce_criterion(pos_logits[mask], pos_labels[mask]) + \
                   bce_criterion(neg_logits[mask], neg_labels[mask])
                   
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            step += 1
            if step % 100 == 0:
                print(f"  Epoch {epoch+1} Step {step}/{len(train_loader)} Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / step
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{config.EPOCHS} | Train Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")
        
        # Validation
        model.eval()
        # Simplified validation (Hit rate calculation is slow, we use Loss for checking)
        # Note: Proper Metric is Hit@10 / NDCG@10
        print("  Evaluating...")
        val_loss_sum = 0
        val_step = 0
        with torch.no_grad():
            for input_ids, gt_item in val_loader:
                # Negative sampling for validation
                target_neg = np.random.randint(1, item_num+1, size=gt_item.shape)
                
                input_ids_t = torch.tensor(input_ids, device=config.DEVICE, dtype=torch.long)
                gt_item_t = torch.tensor(gt_item, device=config.DEVICE, dtype=torch.long).unsqueeze(1) # (Batch, 1)
                target_neg_t = torch.tensor(target_neg, device=config.DEVICE, dtype=torch.long).unsqueeze(1)
                
                # We need to simulate sequence: append GT to input just to get embedding?
                # Actually, model(input, pos)
                pos_logits = model(input_ids_t, gt_item_t) # returns (Batch, 1) (last step effectively)
                neg_logits = model(input_ids_t, target_neg_t)
                
                # Last step mask
                # Actually validation logic here is slightly approximate to reuse forward structure
                loss = bce_criterion(pos_logits, torch.ones_like(pos_logits)) + \
                       bce_criterion(neg_logits, torch.zeros_like(neg_logits))
                val_loss_sum += loss.item()
                val_step += 1
                # Remove early break to evaluate full validation set
                # if val_step > 200: break
        
        val_loss = val_loss_sum / val_step
        print(f"  Val Loss: {val_loss:.4f}")
        
        # 更新学习率
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            # Save Checkpoint
            if os.path.exists(config.MODEL_SAVE_PATH):
                shutil.rmtree(config.MODEL_SAVE_PATH)
            os.makedirs(config.MODEL_SAVE_PATH)
            torch.save({
                'model_state_dict': model.state_dict(),
                'item2idx': item2idx,
                'idx2item': idx2item,
                'config': config.__dict__
            }, os.path.join(config.MODEL_SAVE_PATH, "transformer_model.pt"))
            print(f"  ✨ Model Saved to {config.MODEL_SAVE_PATH}")

    # 8. 演示预测
    print("\n" + "="*30)
    print("🔮 模型预测演示")
    print("="*30)
    
    # 随机选几个验证集用户
    demo_indices = np.random.choice(len(val_dataset), 3, replace=False)
    model.eval()
    
    for idx in demo_indices:
        input_ids, gt_item = val_dataset[idx] # input_ids is tensor
        input_ids = input_ids.unsqueeze(0).to(config.DEVICE)
        
        # 预测全量 Item scores
        # 由于 Item 数量巨大 (20w+)，实际上这里只对 100 个随机负样本 + 1 个正样本进行排序演示
        # 真正生产环境使用 Faiss 或 Annoy
        
        rand_candidates = np.random.randint(1, item_num+1, 100).tolist()
        candidates = list(set(rand_candidates + [gt_item.item()]))
        
        scores = model.predict(input_ids, candidates) # (1, num_cand)
        scores = scores.cpu().detach().numpy()[0]
        
        # Sort
        sorted_indices = np.argsort(scores)[::-1]
        top_k = sorted_indices[:3]
        
        print(f"\nUser Sequence (Last 5): {[idx2item.get(i,0) for i in input_ids[0].tolist() if i!=0][-5:]}")
        print(f"Ground Truth Next: {idx2item.get(gt_item.item())}")
        print(f"Top 3 Predictions:")
        for rank, cand_idx in enumerate(top_k):
            item_id = candidates[cand_idx]
            print(f"  {rank+1}. Item {idx2item[item_id]} (Score: {scores[cand_idx]:.2f})")
            if item_id == gt_item.item():
                print("     --> HIT! 🎯")

    spark.stop()

def evaluate_model(model, val_dataset, item_num, device, k=10, num_users=100):
    model.eval()
    hit, ndcg, mrr = [], [], []
    users = np.random.choice(len(val_dataset), num_users, replace=False)
    for idx in users:
        input_ids, gt_item = val_dataset[idx]
        input_ids = input_ids.unsqueeze(0).to(device)
        gt_item = gt_item.item()
        # 采样100个负样本+1个正样本
        rand_candidates = np.random.randint(1, item_num+1, 100).tolist()
        candidates = list(set(rand_candidates + [gt_item]))
        scores = model.predict(input_ids, candidates).cpu().detach().numpy()[0]
        # 排序
        rank = np.argsort(scores)[::-1]
        ranked_items = [candidates[i] for i in rank]
        if gt_item in ranked_items[:k]:
            hit.append(1)
            rank_idx = ranked_items.index(gt_item)
            ndcg.append(1 / np.log2(rank_idx + 2))
            mrr.append(1 / (rank_idx + 1))
        else:
            hit.append(0)
            ndcg.append(0)
            mrr.append(0)
    print(f"Hit@{k}: {np.mean(hit):.4f}")
    print(f"NDCG@{k}: {np.mean(ndcg):.4f}")
    print(f"MRR@{k}: {np.mean(mrr):.4f}")

# 用法示例
# evaluate_model(model, val_dataset, item_num, config.DEVICE, k=10, num_users=100)

if __name__ == "__main__":
    main()
