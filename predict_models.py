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
from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.feature import VectorAssembler

# 优先使用本地模型（已通过训练脚本同步），若不存在再回退到 HDFS
MODEL_BASE_LOCAL = "/home/hduser/桌面/project/model_store_stage4"
MODEL_BASE_HDFS = "hdfs://node01:9000/user/hduser/project/model_store_stage4_hdfs"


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

# ================= Transformer / SASRec 模型结构 =================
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
        # args can be object or dict
        if isinstance(args, dict):
            self.dev = args.get('DEVICE', 'cpu')
            self.hidden_units = args['HIDDEN_UNITS']
            self.max_seq_len = args['MAX_SEQ_LEN']
            self.dropout_rate = args['DROPOUT_RATE']
            self.num_blocks = args['NUM_BLOCKS']
            self.num_heads = args['NUM_HEADS']
        else:
            self.dev = args.DEVICE
            self.hidden_units = args.HIDDEN_UNITS
            self.max_seq_len = args.MAX_SEQ_LEN
            self.dropout_rate = args.DROPOUT_RATE
            self.num_blocks = args.NUM_BLOCKS
            self.num_heads = args.NUM_HEADS
        
        # Embeddings
        self.item_emb = nn.Embedding(item_num + 1, self.hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(self.max_seq_len, self.hidden_units)
        self.emb_dropout = nn.Dropout(p=self.dropout_rate)

        # Transformer Blocks
        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()

        self.last_layernorm = nn.LayerNorm(self.hidden_units, eps=1e-8)

        for _ in range(self.num_blocks):
            new_attn_layernorm = nn.LayerNorm(self.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = nn.MultiheadAttention(self.hidden_units, self.num_heads, self.dropout_rate)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = nn.LayerNorm(self.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(self.hidden_units, self.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

    def log2feats(self, log_seqs):
        # log_seqs: (batch_size, max_seq_len)
        device = self.item_emb.weight.device
        seqs = self.item_emb(torch.tensor(log_seqs, dtype=torch.long, device=device))
        seqs *= self.item_emb.embedding_dim ** 0.5
        
        positions = np.tile(np.array(range(log_seqs.shape[1])), [log_seqs.shape[0], 1])
        seqs += self.pos_emb(torch.tensor(positions, dtype=torch.long, device=device))
        seqs = self.emb_dropout(seqs)

        # Generate Attention Mask
        timeline_mask = (torch.tensor(log_seqs == 0, dtype=torch.bool, device=device))
        seqs *= ~timeline_mask.unsqueeze(-1) 

        tl = seqs.shape[1]
        attn_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=device))

        for i in range(len(self.attention_layers)):
            Q = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](Q.transpose(0, 1), Q.transpose(0, 1), Q.transpose(0, 1), attn_mask=attn_mask)
            seqs = Q + mha_outputs.transpose(0, 1)

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs *= ~timeline_mask.unsqueeze(-1)

        log_feats = self.last_layernorm(seqs) 
        return log_feats

    def predict(self, user_seqs, item_indices):
        log_feats = self.log2feats(user_seqs) 
        final_feat = log_feats[:, -1, :] 
        device = self.item_emb.weight.device
        item_embs = self.item_emb(torch.tensor(item_indices, dtype=torch.long, device=device))
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)
        return logits


# ================= 模型加载与包装 =================

class PredictorSystem:
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.cat_map = load_item_category_map(spark)

        # 选择可用的模型路径（本地优先，HDFS 作为回退）
        def pick_path(subdir: str, allow_hdfs: bool = False) -> str:
            local_path = os.path.join(MODEL_BASE_LOCAL, subdir)
            if os.path.exists(local_path):
                return "file://" + local_path
            if allow_hdfs:
                return os.path.join(MODEL_BASE_HDFS, subdir)
            raise FileNotFoundError(f"Model subdir not found locally: {local_path}")

        # 1. Popularity
        logger.info("loading Popularity...")
        pop_path = pick_path("popularity_top20")
        pop_df = spark.read.parquet(pop_path)
        self.top_items = [row.itemid for row in pop_df.collect()]

        # 2. ItemCF (sim dict)
        logger.info("loading ItemCF...")
        try:
            itemcf_path = pick_path("itemcf_top10")
            sim_df = spark.read.parquet(itemcf_path)
        except Exception as e:
            logger.warning(f"itemcf_top10 unavailable ({e}), trying itemcf_top5 locally ...")
            itemcf_path = pick_path("itemcf_top5")
            sim_df = spark.read.parquet(itemcf_path)
        self.sim_dict = {}
        for row in sim_df.collect():
            self.sim_dict.setdefault(int(row.item_a), []).append((int(row.item_b), float(row.cooc_count)))

        # 3. ALS
        logger.info("loading ALS...")
        als_path = pick_path("als_model")
        self.als_model = ALSModel.load(als_path)
        
        # 4. Transformer (SASRec)
        logger.info("loading Transformer (SASRec)...")
        self.transformer_available = False
        trans_path = "/home/hduser/桌面/project/model_store_transformer/transformer_model.pt"
        if os.path.exists(trans_path):
            try:
                checkpoint = torch.load(trans_path, map_location='cpu', weights_only=False)
                self.item2idx = checkpoint['item2idx']
                self.idx2item = checkpoint['idx2item']
                
                # 手动填补配置参数 (以防 config 为空)
                loaded_config = checkpoint.get('config', {})
                # 默认参数 (需与 train_transformer_recsys.py 保持一致)
                default_config = {
                    'HIDDEN_UNITS': 64,
                    'MAX_SEQ_LEN': 50,
                    'DROPOUT_RATE': 0.5,
                    'NUM_BLOCKS': 3,
                    'NUM_HEADS': 4,
                    'DEVICE': 'cpu'
                }
                # 合并配置 (优先用加载的)
                if isinstance(loaded_config, dict):
                    default_config.update(loaded_config)
                    self.trans_config = default_config
                else:
                    self.trans_config = default_config # 如果是对象且dict为空，直接用默认
                
                # 强制 CPU
                self.trans_config['DEVICE'] = 'cpu'

                self.trans_model = SASRec(len(self.idx2item), self.trans_config)
                self.trans_model.load_state_dict(checkpoint['model_state_dict'])
                self.trans_model.eval()
                self.transformer_available = True
            except Exception as e:
                logger.error(f"Failed to load Transformer model: {e}")
        else:
             logger.warning(f"Transformer model not found at {trans_path}")

        # 5. 逻辑回归模型 (Logistic Regression Pipeline)
        logger.info("loading Logistic Regression Pipeline...")
        self.lr_available = False
        lr_path = os.path.join(MODEL_BASE_LOCAL, "model")
        if os.path.exists(lr_path):
            try:
                self.lr_pipeline = PipelineModel.load("file://" + lr_path)
                self.lr_available = True
                logger.info("Logistic Regression model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load Logistic Regression model: {e}")
        else:
            logger.warning(f"Logistic Regression model not found at {lr_path}")
        
        # 6. 随机森林模型 (Random Forest Classifier)
        logger.info("loading Random Forest Classifier...")
        self.rf_available = False
        rf_path = os.path.join(MODEL_BASE_LOCAL, "my_model", "my_model_files")
        if os.path.exists(rf_path):
            try:
                self.rf_model = RandomForestClassificationModel.load("file://" + rf_path)
                self.rf_available = True
                logger.info("Random Forest model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load Random Forest model: {e}")
        else:
            logger.warning(f"Random Forest model not found at {rf_path}")
        
        # 加载商品特征数据（用于分类模型预测）
        logger.info("Loading item features for classification models...")
        self.item_features_df = None
        try:
            # 从本地清洗后的事件数据动态构建商品特征
            events_path = "file:///home/hduser/桌面/project/cleaned_results/events_cleaned"
            events_df = spark.read.csv(events_path, header=True, inferSchema=True)
            logger.info(f"Loaded {events_df.count()} events from local cleaned data")
            
            # 构建商品特征
            item_stats = events_df.groupBy("itemid").agg(
                F.count(F.when(F.col("event") == "view", 1)).alias("item_view_count"),
                F.count(F.when(F.col("event") == "addtocart", 1)).alias("item_cart_count"),
                F.count(F.when(F.col("event") == "transaction", 1)).alias("item_buy_count")
            )
            
            # 计算转化率
            item_features = item_stats.withColumn(
                "item_conversion_rate",
                F.when(F.col("item_view_count") > 0, 
                       F.col("item_buy_count") / F.col("item_view_count")).otherwise(0.0)
            )
            
            # 添加类目信息
            cat_df = spark.createDataFrame(
                [(int(k), int(v[0])) for k, v in self.cat_map.items() if v[0] is not None],
                ["itemid", "categoryid"]
            )
            self.item_features_df = item_features.join(cat_df, "itemid", "left").fillna(-1, subset=["categoryid"])
            self.item_features_df.cache()
            logger.info(f"Item features built successfully: {self.item_features_df.count()} items with features")
        except Exception as e:
            logger.error(f"Failed to build item features from local events: {e}")
            import traceback
            traceback.print_exc()
        
        # 用于分类模型的特征列
        self.feature_cols = ["item_view_count", "item_cart_count", "item_buy_count", 
                            "item_conversion_rate", "categoryid"]

        # 7. SASRec (Trans Matrix) - Keep as fallback or legacy
        # logger.info("loading SASRec Matrix (Lite)...")
        # trans_df = spark.read.parquet(os.path.join("file://" + MODEL_BASE, "sasrec_trans_matrix"))

        # self.trans_dict = {}
        # for row in trans_df.collect():
        #     self.trans_dict.setdefault(int(row.itemid), []).append((int(row.next_item), float(row.cnt)))
        
        # 构建类目到商品的索引，用于快速查找同类目商品
        logger.info("Building category index for fast lookup...")
        self.category_to_items = {}  # category_id -> list of item_ids in sim_dict
        self.category_to_transformer_items = {}  # category_id -> list of item_ids in item2idx
        
        # 为ItemCF构建索引
        for item_id in self.sim_dict.keys():
            cat_info = self.cat_map.get(item_id)
            if cat_info:
                cat_id = cat_info[0]
                if cat_id not in self.category_to_items:
                    self.category_to_items[cat_id] = []
                self.category_to_items[cat_id].append(item_id)
        
        # 为Transformer构建索引
        if self.transformer_available:
            for item_id, idx in self.item2idx.items():
                if idx == 0:  # 跳过padding
                    continue
                cat_info = self.cat_map.get(item_id)
                if cat_info:
                    cat_id = cat_info[0]
                    if cat_id not in self.category_to_transformer_items:
                        self.category_to_transformer_items[cat_id] = []
                    self.category_to_transformer_items[cat_id].append(item_id)
        
        logger.info(f"Category index built: {len(self.category_to_items)} categories for ItemCF, {len(self.category_to_transformer_items)} for Transformer")

    def recommend_popularity(self, k=3, filter_items=[]):
        filtered = [x for x in self.top_items if x not in filter_items]
        return {'items': filtered[:k], 'is_fallback': False, 'fallback_reason': None}

    def recommend_itemcf(self, history_item, k=3):
        """ItemCF推荐：基于商品共现关系
        返回: {'items': [...], 'is_fallback': bool, 'fallback_reason': str}
        """
        try:
            candidates = self.sim_dict.get(history_item, [])
            
            # 如果当前商品没有直接的共现记录，使用预建索引快速查找同类目商品
            if not candidates:
                logger.info(f"ItemCF: item {history_item} not in similarity dict, trying category fallback")
                cat_info = self.cat_map.get(history_item)
                if cat_info:
                    cat_id = cat_info[0]
                    # 使用预建索引快速查找同类目商品
                    same_cat_items = self.category_to_items.get(cat_id, [])
                    if same_cat_items:
                        # 取第一个有共现记录的商品作为代理
                        proxy_item = same_cat_items[0]
                        candidates = self.sim_dict.get(proxy_item, [])
                        logger.info(f"ItemCF: using proxy item {proxy_item} from same category {cat_id}")
            
            # 性能优化：限制候选集大小，避免超大列表排序
            if len(candidates) > 1000:
                candidates = candidates[:1000]
            
            # 排序取 Top K
            sorted_cand = sorted(candidates, key=lambda x: x[1], reverse=True)
            result = [x[0] for x in sorted_cand[:k]]
            
            # 如果结果不足k个，用热门商品填充
            if len(result) < k:
                logger.info(f"ItemCF: item {history_item} has only {len(result)} similar items, filling with popularity")
                for item in self.top_items:
                    if item not in result and item != history_item:
                        result.append(item)
                        if len(result) >= k:
                            break
            return {'items': result[:k], 'is_fallback': False, 'fallback_reason': None}
        except Exception as e:
            logger.error(f"ItemCF recommendation failed for item {history_item}: {e}")
            fallback_items = self.recommend_popularity(k)['items'] if isinstance(self.recommend_popularity(k), dict) else self.recommend_popularity(k)
            return {
                'items': fallback_items,
                'is_fallback': True,
                'fallback_reason': '当前商品不在相似度字典中，且同类目中也没有可用的代理商品'
            }

    def recommend_als(self, user_id, k=3, current_items=None, boost_weight=3.0):
        """ALS推荐，支持对当前浏览商品加权
        
        Args:
            user_id: 用户ID
            k: 返回推荐数量
            current_items: 当前浏览的商品列表，用于加权
            boost_weight: 当前商品的加权系数
        """
        if user_id is None:
            logger.warning("ALS cold-start: anonymous user, returning popularity")
            fallback_items = self.recommend_popularity(k)['items']
            return {
                'items': fallback_items,
                'is_fallback': True,
                'fallback_reason': '用户ID为空（匿名用户），ALS模型需要用户历史行为数据才能进行个性化推荐'
            }

        # 获取当前商品的类目信息
        current_categories = set()
        current_set = set(current_items) if current_items else set()
        if current_items:
            for item in current_items:
                cat_info = self.cat_map.get(item)
                if cat_info:
                    current_categories.add(cat_info[0])
                    if cat_info[1] and cat_info[1] != -1:
                        current_categories.add(cat_info[1])

        user_df = self.spark.createDataFrame([(user_id,)], ["visitorid"])
        try:
            # 获取更多候选项
            fetch_k = k * 10
            recs = self.als_model.recommendForUserSubset(user_df, fetch_k).collect()
            
            if recs and len(recs[0].recommendations) > 0:
                base_result = [(x.itemid, x.rating) for x in recs[0].recommendations]
                
                # 分离同类目和非同类目的推荐
                same_cat_items = []
                other_items = []
                
                for item_id, score in base_result:
                    if item_id in current_set:
                        continue  # 排除当前浏览的商品
                    
                    item_cat = self.cat_map.get(item_id, (None, None))
                    if item_cat[0] in current_categories or item_cat[1] in current_categories:
                        same_cat_items.append((item_id, score * boost_weight))
                    else:
                        other_items.append((item_id, score))
                
                # 优先返回同类目商品，然后是其他商品
                same_cat_items.sort(key=lambda x: x[1], reverse=True)
                other_items.sort(key=lambda x: x[1], reverse=True)
                
                # 混合策略：至少保证一个同类目商品（如果有的话）
                result = []
                if same_cat_items:
                    result.append(same_cat_items[0][0])  # 添加最佳同类目商品
                    same_cat_items = same_cat_items[1:]
                
                # 填充剩余位置
                combined = same_cat_items + other_items
                combined.sort(key=lambda x: x[1], reverse=True)
                for item_id, _ in combined:
                    if item_id not in result:
                        result.append(item_id)
                    if len(result) >= k:
                        break
                
                if result:
                    logger.info(f"ALS recommended {len(result)} items for user {user_id}, same_cat: {len(same_cat_items)}")
                    return {'items': result[:k], 'is_fallback': False, 'fallback_reason': None}
        except Exception as e:
            logger.error(f"ALS recommendation failed for user {user_id}: {e}")
        
        # 回退：返回同类目热门商品
        logger.warning(f"ALS: falling back to category-based popularity")
        result = []
        if current_categories:
            for cat_id in current_categories:
                cat_items = self.category_to_items.get(cat_id, [])
                for item in cat_items:
                    if item not in current_set and item not in result:
                        result.append(item)
                    if len(result) >= k:
                        break
                if len(result) >= k:
                    break
        
        # 如果还不够，用全局热门填充
        if len(result) < k:
            for item in self.top_items:
                if item not in result and item not in current_set:
                    result.append(item)
                if len(result) >= k:
                    break
        
        return {
            'items': result[:k],
            'is_fallback': True,
            'fallback_reason': '该用户不在ALS训练数据中或模型推荐返回结果为空，已回退到热门商品'
        }

    def recommend_transformer(self, history_items, k=3):
        if not self.transformer_available:
            logger.warning("Transformer model not available, returning popularity")
            fallback_items = self.recommend_popularity(k)['items']
            return {
                'items': fallback_items,
                'is_fallback': True,
                'fallback_reason': 'Transformer (SASRec) 模型文件未成功加载或不存在'
            }

        
        # Convert items to indices
        seq_ids = [self.item2idx.get(item, 0) for item in history_items]
        # Filter 0s
        seq_ids = [s for s in seq_ids if s != 0]
        
        if not seq_ids:
            # 如果当前商品不在训练集中，使用预建索引快速查找同类目商品
            logger.warning(f"Transformer: items {history_items} not in training set")
            for item in history_items:
                cat_info = self.cat_map.get(item)
                if cat_info:
                    cat_id = cat_info[0]
                    # 使用预建索引快速查找
                    same_cat_items = self.category_to_transformer_items.get(cat_id, [])
                    if same_cat_items:
                        proxy_item = same_cat_items[0]
                        proxy_idx = self.item2idx.get(proxy_item, 0)
                        if proxy_idx != 0:
                            seq_ids = [proxy_idx]
                            logger.info(f"Transformer: using proxy item {proxy_item} from same category {cat_id}")
                            break
            
            if not seq_ids:
                logger.warning("Transformer: no valid items found, returning popularity")
                fallback_items = self.recommend_popularity(k)['items']
                return {
                    'items': fallback_items,
                    'is_fallback': True,
                    'fallback_reason': '输入商品不在Transformer训练集的词表中，且同类目中也没有可用的代理商品'
                }
            
        # Truncate/Pad
        max_len = self.trans_config['MAX_SEQ_LEN']
        if len(seq_ids) > max_len:
            seq_ids = seq_ids[-max_len:]
        else:
            seq_ids = [0] * (max_len - len(seq_ids)) + seq_ids
            
        input_tensor = torch.tensor([seq_ids], dtype=torch.long) # (1, seq_len)
        
        # Predict on all items (or a large subset if too slow)
        # Here we do full softmax over item vocab? No, logit dot product.
        # Since I created a `predict` method in SASRec that takes item_indices...
        # Let's predict for ALL items to get the top K.
        # item2idx has ~200k items. Evaluating 200k might be slow but feasible for 1 user.
        # Let's see.
        
        all_item_indices = list(self.idx2item.keys())
        # To avoid OM, maybe process in chunks or valid items?
        # For demo, let's just use all_item_indices
        
        # NOTE: If too slow, we should use Faiss.
        try:
           with torch.no_grad():
               # We use the method I added to SASRec class
               logits = self.trans_model.predict(input_tensor, all_item_indices)
               scores = logits[0].numpy()
               
           # Sort top K
           top_indices_arg = np.argsort(scores)[::-1][:k]
           
           top_items = [self.idx2item[all_item_indices[i]] for i in top_indices_arg]
           logger.info(f"Transformer recommended: {top_items}")
           if top_items:
               return {'items': top_items, 'is_fallback': False, 'fallback_reason': None}
           else:
               fallback_items = self.recommend_popularity(k)['items']
               return {
                   'items': fallback_items,
                   'is_fallback': True,
                   'fallback_reason': 'Transformer模型预测未返回有效结果'
               }
        except Exception as e:
            logger.error(f"Transformer Prediction Error: {e}")
            fallback_items = self.recommend_popularity(k)['items']
            return {
                'items': fallback_items,
                'is_fallback': True,
                'fallback_reason': f'Transformer模型预测过程发生异常：张量维度不匹配或内存不足'
            }

    def _prepare_classification_candidates(self, current_item, category_id=None, max_candidates=500):
        """
        为分类模型准备候选商品集
        返回带特征的候选商品 DataFrame
        
        策略：优先使用同类目商品，避免直接使用最热门商品（前20），以提供更多样化的候选集
        """
        if self.item_features_df is None:
            logger.warning("Item features not available")
            return None
        
        try:
            # 确定目标类目
            if category_id is None:
                cat_info = self.cat_map.get(current_item)
                if cat_info:
                    category_id = cat_info[0]
                    logger.info(f"Prepare candidates: item {current_item} in category {category_id}")
            
            candidates_df = None
            same_cat_count = 0
            
            if category_id and category_id != -1:
                # 获取同类目商品
                same_cat_df = self.item_features_df.filter(
                    (F.col("categoryid") == category_id) & (F.col("itemid") != current_item)
                )
                same_cat_count = same_cat_df.count()
                logger.info(f"Found {same_cat_count} candidates in category {category_id}")
                
                if same_cat_count >= max_candidates:
                    # 同类目商品足够多，只用同类目商品
                    candidates_df = same_cat_df.limit(max_candidates)
                    logger.info(f"Using {max_candidates} same-category items as candidates")
                elif same_cat_count > 0:
                    # 同类目商品不够，需要补充其他商品
                    candidates_df = same_cat_df
                    needed = max_candidates - same_cat_count
                    
                    # 排除最热门的前20个商品，使用其他商品补充
                    if len(self.top_items) > 20:
                        supplement_items = [item for item in self.top_items[20:min(len(self.top_items), 20+needed+100)] 
                                           if item != current_item]
                        
                        if supplement_items:
                            supplement_df = self.item_features_df.filter(
                                F.col("itemid").isin(supplement_items[:needed])
                            )
                            candidates_df = candidates_df.unionByName(supplement_df).dropDuplicates(["itemid"])
                            logger.info(f"Added {min(len(supplement_items), needed)} supplement items (excluding top 20 popular)")
            
            # 如果还没有候选集，使用热门商品（排除前20）
            if candidates_df is None or (candidates_df.count() if candidates_df is not None else 0) == 0:
                logger.info(f"No category candidates found, using popular items (excluding top 20)")
                if len(self.top_items) > 20:
                    supplement_items = [item for item in self.top_items[20:min(len(self.top_items), 20+max_candidates)] 
                                       if item != current_item]
                else:
                    # 如果热门商品不足20个，使用所有热门商品
                    supplement_items = [item for item in self.top_items if item != current_item]
                
                if supplement_items:
                    candidates_df = self.item_features_df.filter(
                        F.col("itemid").isin(supplement_items[:max_candidates])
                    )
                else:
                    # 最后的回退：使用所有商品
                    logger.warning("No supplement items available, using all items")
                    candidates_df = self.item_features_df.filter(
                        F.col("itemid") != current_item
                    ).limit(max_candidates)
            
            final_count = candidates_df.count() if candidates_df is not None else 0
            logger.info(f"Total candidates for classification: {final_count}")
            
            return candidates_df
        except Exception as e:
            logger.error(f"Error in _prepare_classification_candidates: {e}")
            import traceback
            traceback.print_exc()
            # 返回一个安全的默认候选集
            try:
                safe_items = [item for item in self.top_items[:max_candidates] if item != current_item]
                return self.item_features_df.filter(F.col("itemid").isin(safe_items))
            except:
                return None

    def recommend_logistic_regression(self, current_item, k=3, category_id=None):
        """
        使用逻辑回归模型预测购买概率，推荐购买概率最高的商品
        """
        if not self.lr_available:
            logger.warning("Logistic Regression model not available, returning popularity")
            fallback_items = self.recommend_popularity(k)['items']
            return {
                'items': fallback_items,
                'is_fallback': True,
                'fallback_reason': '逻辑回归模型Pipeline未成功加载（模型文件不存在或加载失败）'
            }
        
        try:
            # 准备候选商品
            candidates_df = self._prepare_classification_candidates(current_item, category_id)
            if candidates_df is None:
                logger.warning("No candidates found for LR prediction (None returned)")
                fallback_items = self.recommend_popularity(k)['items']
                return {
                    'items': fallback_items,
                    'is_fallback': True,
                    'fallback_reason': '商品特征数据构建失败（item_features_df未成功构建）'
                }
            
            candidate_count = candidates_df.count()
            if candidate_count == 0:
                logger.warning("No candidates found for LR prediction (0 count)")
                fallback_items = self.recommend_popularity(k)['items']
                return {
                    'items': fallback_items,
                    'is_fallback': True,
                    'fallback_reason': '找不到有效的候选商品（商品类目信息缺失或该类目下没有可推荐商品）'
                }
            
            logger.info(f"LR: prepared {candidate_count} candidates for item {current_item}")
            
            # 检查必需的列是否存在
            required_cols = ["item_view_count", "item_conversion_rate", "itemid"]
            missing_cols = [col for col in required_cols if col not in candidates_df.columns]
            if missing_cols:
                logger.error(f"Missing required columns: {missing_cols}")
                logger.error(f"Available columns: {candidates_df.columns}")
                raise ValueError(f"Missing columns: {missing_cols}")
            
            # Pipeline期望的特征: view_count, item_cvr, avg_hour, recency_val
            # 我们有: item_view_count, item_cart_count, item_buy_count, item_conversion_rate, categoryid
            # 映射策略：
            candidates_df = candidates_df.withColumnRenamed("item_view_count", "view_count") \
                .withColumn("item_cvr", F.col("item_conversion_rate")) \
                .withColumn("avg_hour", F.lit(12.0)) \
                .withColumn("recency_val", F.lit(0.5))
            
            # 填充缺失值
            candidates_df = candidates_df.fillna(0, subset=["view_count", "item_cvr", "avg_hour", "recency_val"])
            
            logger.info(f"LR: feature columns prepared, running prediction...")
            logger.info(f"LR: columns after transformation: {candidates_df.columns}")
            
            # 使用 Pipeline 直接预测
            predictions = self.lr_pipeline.transform(candidates_df)
            
            # 获取概率列并排序（取正类概率）
            # probability是一个Vector结构体，需要使用UDF提取
            from pyspark.sql.types import DoubleType
            
            # 创建UDF来提取概率值
            @F.udf(DoubleType())
            def extract_prob(prob_vector):
                if prob_vector is not None:
                    try:
                        # 尝试访问索引1（正类）
                        return float(prob_vector.values[1]) if hasattr(prob_vector, 'values') else float(prob_vector[1])
                    except:
                        return 0.5
                return 0.5
            
            result_df = predictions.select(
                "itemid",
                extract_prob(F.col("probability")).alias("buy_prob")
            ).orderBy(F.desc("buy_prob"))
            
            # 打印前10个结果的概率分布，用于调试
            top_results = result_df.limit(10).collect()
            logger.info(f"LR top 10 predictions: {[(row.itemid, round(row.buy_prob, 4)) for row in top_results]}")
            
            result = [row.itemid for row in top_results[:k]]
            logger.info(f"Logistic Regression recommended: {result}")
            if result:
                return {'items': result, 'is_fallback': False, 'fallback_reason': None}
            else:
                fallback_items = self.recommend_popularity(k)['items']
                return {
                    'items': fallback_items,
                    'is_fallback': True,
                    'fallback_reason': '逻辑回归模型预测未返回有效结果'
                }
            
        except Exception as e:
            logger.error(f"Logistic Regression prediction failed: {e}")
            import traceback
            traceback.print_exc()
            fallback_items = self.recommend_popularity(k)['items']
            return {
                'items': fallback_items,
                'is_fallback': True,
                'fallback_reason': '逻辑回归模型预测过程发生异常（特征转换失败或Pipeline执行错误）'
            }

    def recommend_random_forest(self, current_item, k=3, category_id=None):
        """
        使用随机森林模型预测购买概率，推荐购买概率最高的商品
        """
        if not self.rf_available:
            logger.warning("Random Forest model not available, returning popularity")
            fallback_items = self.recommend_popularity(k)['items']
            return {
                'items': fallback_items,
                'is_fallback': True,
                'fallback_reason': '随机森林模型未成功加载（模型文件不存在或加载失败）'
            }
        
        try:
            # 准备候选商品
            candidates_df = self._prepare_classification_candidates(current_item, category_id)
            if candidates_df is None:
                logger.warning("No candidates found for RF prediction (None returned)")
                fallback_items = self.recommend_popularity(k)['items']
                return {
                    'items': fallback_items,
                    'is_fallback': True,
                    'fallback_reason': '商品特征数据构建失败（item_features_df未成功构建）'
                }
            
            candidate_count = candidates_df.count()
            if candidate_count == 0:
                logger.warning("No candidates found for RF prediction (0 count)")
                fallback_items = self.recommend_popularity(k)['items']
                return {
                    'items': fallback_items,
                    'is_fallback': True,
                    'fallback_reason': '找不到有效的候选商品（商品类目信息缺失或该类目下没有可推荐商品）'
                }
            
            logger.info(f"RF: prepared {candidate_count} candidates for item {current_item}")
            
            # 确保所有特征列都存在，不存在的填充为0
            for col in self.feature_cols:
                if col not in candidates_df.columns:
                    candidates_df = candidates_df.withColumn(col, F.lit(0))
            
            # 填充缺失值
            candidates_df = candidates_df.fillna(0, subset=self.feature_cols)
            
            # 需要手动组装特征向量
            assembler = VectorAssembler(
                inputCols=self.feature_cols,
                outputCol="features",
                handleInvalid="skip"
            )
            
            # 组装特征
            features_df = assembler.transform(candidates_df)
            
            # 使用随机森林预测
            predictions = self.rf_model.transform(features_df)
            
            # 获取概率列并排序
            # probability是一个结构体 DenseVector/SparseVector，需要使用UDF或getItem提取
            # 使用 col.values[1] 提取正类概率
            from pyspark.sql.types import DoubleType
            
            # 创建UDF来提取概率值
            @F.udf(DoubleType())
            def extract_prob(prob_vector):
                if prob_vector is not None:
                    try:
                        # 尝试访问索引1（正类）
                        return float(prob_vector.values[1]) if hasattr(prob_vector, 'values') else float(prob_vector[1])
                    except:
                        return 0.5
                return 0.5
            
            result_df = predictions.select(
                "itemid",
                extract_prob(F.col("probability")).alias("buy_prob")
            ).orderBy(F.desc("buy_prob")).limit(k)
            
            result = [row.itemid for row in result_df.collect()]
            logger.info(f"Random Forest recommended: {result}")
            if result:
                return {'items': result, 'is_fallback': False, 'fallback_reason': None}
            else:
                fallback_items = self.recommend_popularity(k)['items']
                return {
                    'items': fallback_items,
                    'is_fallback': True,
                    'fallback_reason': '随机森林模型预测未返回有效结果'
                }
            
        except Exception as e:
            logger.error(f"Random Forest prediction failed: {e}")
            import traceback
            traceback.print_exc()
            fallback_items = self.recommend_popularity(k)['items']
            return {
                'items': fallback_items,
                'is_fallback': True,
                'fallback_reason': '随机森林模型预测过程发生异常（特征组装失败或VectorAssembler错误）'
            }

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
    sample_users = events.filter("event = 'transaction'").select("visitorid").distinct().limit(3).collect()
    user_ids = [r.visitorid for r in sample_users]
    
    print("\n" + "="*50)
    print("      Retailrocket 推荐模型演示 (5合1)")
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
        
        # 4. Transformer
        rec4 = system.recommend_transformer(history_items)
        print(f"🤖 [模型4 SASRec]     : {format_recs(rec4, system.cat_map)}")
        
    spark.stop()

if __name__ == "__main__":
    main()
