#!/usr/bin/env python3
"""
评估 ItemCF 预计算 Top-N 推荐（不训练）
- 读取 model_store_stage4/itemcf_top10 下的 parquet（支持 Spark 写出的常见格式）
- 构建本地用户序列（cleaned_results/events_cleaned）
- 使用 Leave-One-Out 验证：Input=seq[:-2], GT=seq[-2]
- 对于每个用户，使用最近交互的 item 作为种子，取该 item 的 Top-K 推荐，计算 Hit@K/NDCG@K/MRR@K
"""

import os
import glob
import csv
import argparse
from collections import defaultdict
import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# 默认参数来自训练脚本一致
from train_transformer_recsys import config


def load_itemcf_topn(parquet_dir, topk=10):
    # 强制使用本地文件系统（避免默认 hdfs 前缀）
    # Run Spark in local mode so executors run on this host and can access local files
    spark = SparkSession.builder.master('local[*]').appName('eval_itemcf') \
        .config('spark.hadoop.fs.defaultFS', 'file:///') \
        .config('spark.sql.session.timeZone', 'UTC') \
        .getOrCreate()

    df = spark.read.parquet(parquet_dir)
    # inspect columns and try common schemas
    cols = df.schema.names

    # possible formats:
    # 1) columns: ['itemid','recommendations'] where recommendations is array<struct<itemid,score>>
    # 2) columns: ['item','rec_items','scores'] or ['item','recList']

    mapping = dict()  # item -> [rec_item_1, rec_item_2, ...]

    # Case: recommendations array of structs
    if 'recommendations' in cols:
        rows = df.select('itemid', 'recommendations').collect()
        for r in rows:
            item = r['itemid']
            recs = r['recommendations'] or []
            rec_items = []
            for s in recs:
                # struct keys might be 'itemid' or 'item' and score key might vary
                if 'itemid' in s.asDict():
                    rec_items.append(s['itemid'])
                elif 'item' in s.asDict():
                    rec_items.append(s['item'])
                else:
                    # pick first field
                    rec_items.append(list(s.asDict().values())[0])
            mapping[item] = rec_items[:topk]
        spark.stop()
        return mapping

    # Case: columns with rec list as array of ints under different name
    # try common names
    possible_rec_cols = [c for c in cols if 'rec' in c.lower() or 'neighbor' in c.lower() or 'recommend' in c.lower()]
    if len(possible_rec_cols) > 0:
        rc = possible_rec_cols[0]
        rows = df.select(df.columns[0], rc).collect()
        for r in rows:
            item = r[0]
            recs = r[1] or []
            # recs may be array<int> or array<struct>
            if len(recs) > 0 and hasattr(recs[0], 'asDict'):
                rec_items = [x.asDict().get('itemid') or x.asDict().get('item') or list(x.asDict().values())[0] for x in recs]
            else:
                rec_items = list(recs)
            mapping[item] = rec_items[:topk]
        spark.stop()
        return mapping

    # Fallback: try to collect two columns (item, recitem, score) flattened
    if len(cols) >= 2:
        # assume schema like (item, rec_item, score)
        rows = df.collect()
        for r in rows:
            vals = r.asDict()
            keys = list(vals.keys())
            item = vals[keys[0]]
            # try to find rec item col (second col)
            rec = vals[keys[1]]
            if item not in mapping:
                mapping[item] = []
            mapping[item].append(rec)
        spark.stop()
        # trim
        mapping = {k: v[:topk] for k,v in mapping.items()}
        return mapping

    spark.stop()
    raise RuntimeError('Unrecognized itemcf parquet schema: ' + str(cols))


def build_sequences_local(data_dir='cleaned_results/events_cleaned', min_len=5, allowed_events=None):
    if allowed_events is None:
        allowed_events = set(['view', 'addtocart', 'transaction'])

    user_buf = defaultdict(list)
    files = sorted(glob.glob(os.path.join(data_dir, '*.csv')))
    if not files:
        raise FileNotFoundError(f'No CSV files under {data_dir}')

    for f in files:
        with open(f, 'r') as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                try:
                    if r.get('event') not in allowed_events:
                        continue
                    vid = r.get('visitorid')
                    item = r.get('itemid')
                    ts = int(r.get('timestamp')) if r.get('timestamp') else 0
                    if vid is None or item is None or item == '':
                        continue
                    try:
                        item_int = int(item)
                    except Exception:
                        continue
                    user_buf[vid].append((ts, item_int))
                except Exception:
                    continue

    sequences = []
    for vid, evs in user_buf.items():
        evs_sorted = sorted(evs, key=lambda x: x[0])
        seq = [it for _, it in evs_sorted]
        if len(seq) >= min_len:
            sequences.append(seq)
    return sequences


def evaluate_itemcf(mapping, sequences, topk=10, k=10, num_users=None):
    # mapping: item -> list of recommended item ids (in descending score order)
    rng = np.random.RandomState(42)
    indices = list(range(len(sequences)))
    if num_users is not None and num_users < len(indices):
        indices = list(rng.choice(indices, num_users, replace=False))

    hits = []
    ndcgs = []
    mrrs = []

    for idx in indices:
        seq = sequences[idx]
        # use Leave-One-Out as defined: Input=seq[:-2], GT=seq[-2]
        if len(seq) < 2:
            continue
        input_seq = seq[:-2]
        gt = seq[-2]
        if len(input_seq) == 0:
            # no seed item to recommend from
            hits.append(0); ndcgs.append(0); mrrs.append(0); continue

        seed = input_seq[-1]
        recs = mapping.get(seed, [])
        if len(recs) == 0:
            hits.append(0); ndcgs.append(0); mrrs.append(0); continue

        # evaluate top-k
        ranked = recs[:k]
        if gt in ranked:
            hits.append(1)
            rank_pos = ranked.index(gt)
            ndcgs.append(1.0 / np.log2(rank_pos + 2))
            mrrs.append(1.0 / (rank_pos + 1))
        else:
            hits.append(0); ndcgs.append(0); mrrs.append(0)

    return {
        f'Hit@{k}': float(np.mean(hits)) if len(hits)>0 else 0.0,
        f'NDCG@{k}': float(np.mean(ndcgs)) if len(ndcgs)>0 else 0.0,
        f'MRR@{k}': float(np.mean(mrrs)) if len(mrrs)>0 else 0.0,
        'evaluated_users': len(hits)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parquet_dir', default='model_store_stage4/itemcf_top10')
    parser.add_argument('--data_dir', default='cleaned_results/events_cleaned')
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--num_users', type=int, default=500)
    parser.add_argument('--use_all', action='store_true')
    args = parser.parse_args()

    print('Loading itemcf top-n from', args.parquet_dir)
    mapping = load_itemcf_topn(args.parquet_dir, topk=args.topk)
    print('Loaded mapping for', len(mapping), 'seed items')

    print('Building user sequences from', args.data_dir)
    sequences = build_sequences_local(args.data_dir, min_len=config.MIN_SEQ_LEN)
    print('Built', len(sequences), 'sequences (min_len=', config.MIN_SEQ_LEN, ')')

    num_users = None if args.use_all else args.num_users
    metrics = evaluate_itemcf(mapping, sequences, topk=args.topk, k=args.k, num_users=num_users)

    print('\nEvaluation Results (ItemCF Top-N):')
    for k, v in metrics.items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
