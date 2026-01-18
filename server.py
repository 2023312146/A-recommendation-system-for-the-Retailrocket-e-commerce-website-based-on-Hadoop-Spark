from flask import Flask, jsonify, request, render_template
import os
import random
import logging
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from predict_models import PredictorSystem, load_item_category_map, format_recs

app = Flask(__name__, template_folder='templates', static_folder='static')

# Global State
spark = None
system = None
category_tree = {}
cat_items_map = {}
demo_user_id = 140693  # A specific user ID known to have some history or just random valid one

# Initialize Spark & Models
def init_system():
    global spark, system, category_tree, cat_items_map, demo_user_id
    
    if spark is None:
        print("[Server] Initializing Spark...")
        spark = SparkSession.builder \
            .appName("Retailrocket_Web_Server") \
            .config("spark.driver.memory", "4g") \
            .config("spark.master", "local[*]") \
            .getOrCreate()
        spark.sparkContext.setLogLevel("ERROR")

    if system is None:
        print("[Server] Loading Models (this may take a minute)...")
        system = PredictorSystem(spark)
        
    print("[Server] Building Category Cache...")
    # Load Category Tree
    cat_df = spark.read.csv("file:///home/hduser/桌面/project/Retailrocket_dataset/category_tree.csv", header=True, inferSchema=True)
    cats = cat_df.collect() # list of Row(categoryid, parentid)
    
    # Build Tree Structure
    # Map: ID -> {id, parent, children: []}
    nodes = {}
    for row in cats:
        cid = int(row.categoryid)
        pid = int(row.parentid) if row.parentid is not None else -1
        if cid not in nodes: nodes[cid] = {'id': cid, 'children': []}
        nodes[cid]['parent'] = pid
        
        # Ensure parent exists
        if pid != -1:
            if pid not in nodes: nodes[pid] = {'id': pid, 'children': []}
            nodes[pid]['children'].append(cid)
            
    # Roots are nodes with parent -1
    roots = [n for k, n in nodes.items() if n.get('parent') == -1]
    category_tree = roots
    
    # Build Cat -> Top Items map
    # We use popularity to pick top items for each category
    # Load properties to link item -> cat
    print("[Server] Linking Items to Categories...")
    # System.cat_map is already loaded by PredictorSystem: {item_id: (cat_id, parent_id)}
    
    # Invert mapping: Cat -> [Items]
    # Filter to only "Popular" items to keep memory usage low for the UI list
    # We have system.top_items (Global Top 50). But we need Top items *per category*.
    # Let's read item properties again just to get a good list, or scan system.cat_map
    
    # To cover more items, we scan cat_map. But we only want to show "Active" items in UI.
    # Let's use the 'popularity_top100' file if we can, or just iterate cat_map keys.
    # cat_map has all mapped items.
    
    temp_cat_map = {} # cat_id -> [item_id, item_id...]
    
    # We want to show items that are actually active/popular.
    # Let's rely on `item_properties` + `events` intersection? Too slow.
    # Simplification: We will just serve items that exist in our cat_map.
    # But there are 200k items. We can't list them all in memory effectively for a simple dictionary if we want sorted order.
    # Refinement: We will only populate `cat_items_map` on demand or limit to first 100 items per category found.
    
    count_per_cat = {}
    for item_id, (cat_id, pid) in system.cat_map.items():
        if cat_id not in count_per_cat: count_per_cat[cat_id] = 0
        if count_per_cat[cat_id] < 50: # Limit 50 items per category
            if cat_id not in cat_items_map: cat_items_map[cat_id] = []
            cat_items_map[cat_id].append(item_id)
            count_per_cat[cat_id] += 1
            
    print("[Server] Initialization Complete.")


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/init')
def api_init():
    if system is None:
        init_system()
    return jsonify({"status": "ready", "user_id": demo_user_id})

@app.route('/api/categories')
def get_categories():
    if not category_tree: init_system()
    return jsonify(category_tree)

@app.route('/api/items/<int:category_id>')
def get_items(category_id):
    if not cat_items_map: init_system()
    items = cat_items_map.get(category_id, [])
    return jsonify(items)

@app.route('/api/predict/<int:item_id>')
def predict(item_id):
    if system is None: init_system()
    
    # Mock History update (In real app, this would be session store)
    # user_history.append(item_id)
    history = [item_id] # Treat as immediate session
    
    # Get Item Info
    cat_info = system.cat_map.get(item_id, (-1, -1))
    item_meta = {
        "id": item_id,
        "category": cat_info[0],
        "parent": cat_info[1]
    }
    
    # Run Models
    results = {}
    
    # 1. Popularity
    rec1 = system.recommend_popularity(3, filter_items=history)
    results['Popularity'] = {
        'recs': _enrich_recs(rec1),
        'reason': '全站最热商品'
    }
    
    # 2. ItemCF
    rec2 = system.recommend_itemcf(item_id, k=3)
    results['ItemCF'] = {
        'recs': _enrich_recs(rec2),
        'reason': f'与商品 {item_id} 经常一起被购买'
    }
    
    # 3. ALS
    # Use demo_user_id
    rec3 = system.recommend_als(demo_user_id, k=3)
    results['ALS'] = {
        'recs': _enrich_recs(rec3),
        'reason': f'基于用户 {demo_user_id} 的长期兴趣 (矩阵分解)'
    }
    
    # 4. NCF
    # Using [Pop + ItemCF + ALS] as candidates
    pool = set(system.top_items + rec2 + rec3)
    rec4 = system.recommend_ncf(demo_user_id, list(pool), k=3)
    results['NCF'] = {
        'recs': _enrich_recs(rec4),
        'reason': '深度学习(NeuMF)对候选集重排序'
    }
    
    # 5. DIN
    rec5 = system.recommend_din_lite([item_id], k=3) # Short history
    results['DIN-lite'] = {
        'recs': _enrich_recs(rec5),
        'reason': '基于当前点击的注意力权重'
    }
    
    # 6. SASRec
    rec6 = system.recommend_sasrec_lite([item_id], k=3)
    results['SASRec-lite'] = {
        'recs': _enrich_recs(rec6),
        'reason': '序列转移概率预测下一跳'
    }
    
    return jsonify({
        "input_item": item_meta,
        "models": results
    })

def _enrich_recs(item_ids):
    data = []
    for iid in item_ids:
        c, p = system.cat_map.get(iid, (None, None))
        data.append({
            "id": iid,
            "category": c,
            "parent": p
        })
    return data

if __name__ == '__main__':
    # Pre-load on start
    # init_system(True) # Optional, can lazy load
    app.run(host='0.0.0.0', port=5000)
