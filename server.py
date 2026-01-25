from flask import Flask, jsonify, request, render_template
import os
import random
import logging
import threading
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from predict_models import PredictorSystem, load_item_category_map, format_recs

app = Flask(__name__, template_folder='templates', static_folder='static')

EVENTS_PATH = "file:///home/hduser/桌面/project/cleaned_results/events_cleaned"
ITEMS_PER_CATEGORY_LIMIT = 500

# Global State
spark = None
system = None
category_tree = {}      # categoryid -> {'id': int, 'parent': int, 'children': []}
root_categories = []    # 根类目列表
category_items = {}     # categoryid -> [item_ids] 该类目下直接归属的商品
demo_user_id = 140693   # 默认用户ID，用于ALS个性化推荐

# Init state flags
init_started = False
init_done = False

# Thread Lock for Initialization
init_lock = threading.Lock()

# Initialize Spark & Models
def init_system():
    global spark, system, category_tree, root_categories, category_items, demo_user_id, init_started, init_done
    
    # Double-checked locking
    if system is not None:
        init_done = True
        return

    with init_lock:
        if system is not None:
            init_done = True
            return

        init_started = True
        print(f"[Server] Initializing System (PID: {os.getpid()})...")
        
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
            
        print("[Server] Building Category Tree from category_tree.csv...")
        
        # ===== 从 category_tree.csv 构建类目树 =====
        cat_df = spark.read.csv(
            "file:///home/hduser/桌面/project/Retailrocket_dataset/category_tree.csv",
            header=True, inferSchema=True
        )
        cat_rows = cat_df.collect()
        
        # 构建类目树结构
        category_tree = {}
        for row in cat_rows:
            cid = int(row.categoryid)
            pid = int(row.parentid) if row.parentid is not None else None
            category_tree[cid] = {
                'id': cid,
                'parent': pid,
                'children': []
            }
        
        # 建立父子关系
        for cid, node in category_tree.items():
            pid = node['parent']
            if pid is not None and pid in category_tree:
                category_tree[pid]['children'].append(cid)
        
        # 找出根类目（parent为None或parent不在树中的）
        root_categories = []
        for cid, node in category_tree.items():
            pid = node['parent']
            if pid is None or pid not in category_tree:
                root_categories.append(cid)
        
        print(f"[Server] Category tree built: {len(category_tree)} categories, {len(root_categories)} root categories")
        
        # ===== 构建类目->商品映射 =====
        # 基于 system.cat_map (item_id -> (category_id, parent_id))
        print("[Server] Building category -> items mapping...")
        category_items = {}
        for item_id, (cat_id, _) in system.cat_map.items():
            if cat_id is not None and cat_id in category_tree:
                if cat_id not in category_items:
                    category_items[cat_id] = []
                category_items[cat_id].append(item_id)
        
        # 统计有商品的类目数
        categories_with_items = len([c for c in category_items if len(category_items[c]) > 0])
        print(f"[Server] {categories_with_items} categories have items")
        
        init_done = True
        print("[Server] Initialization Complete.")


def start_init_async():
    """Kick off initialization in background."""
    global init_started
    if init_started:
        return
    init_started = True
    t = threading.Thread(target=init_system, daemon=True)
    t.start()


@app.route('/')
def index():
    return render_template('home.html')

@app.route('/recommend')
def recommend():
    return render_template('recommend.html')

@app.route('/visualization')
def visualization():
    return render_template('visualization.html')

@app.route('/api/init')
def api_init():
    if not init_done:
        start_init_async()
        return jsonify({"status": "initializing", "user_id": demo_user_id or "guest"})
    return jsonify({"status": "ready", "user_id": demo_user_id or "guest"})


@app.route('/api/category_tree')
def get_category_tree():
    """获取完整的类目树结构"""
    if not init_done:
        init_system()
    
    # 构建返回的树结构，包含商品数量信息
    def build_tree_node(cid):
        node = category_tree.get(cid, {})
        item_count = len(category_items.get(cid, []))
        children_ids = node.get('children', [])
        
        # 递归计算子类目的商品总数
        total_items = item_count
        for child_id in children_ids:
            child_node = build_tree_node(child_id)
            total_items += child_node.get('total_items', 0)
        
        return {
            'id': cid,
            'item_count': item_count,
            'total_items': total_items,
            'children': children_ids
        }
    
    # 只返回有商品的根类目（包括子类目中有商品的）
    result = []
    for root_id in root_categories:
        node = build_tree_node(root_id)
        if node['total_items'] > 0:
            result.append(node)
    
    # 按商品总数排序
    result.sort(key=lambda x: x['total_items'], reverse=True)
    
    return jsonify(result)


@app.route('/api/category/<int:category_id>/children')
def get_category_children(category_id):
    """获取某个类目的子类目"""
    if not init_done:
        init_system()
    
    node = category_tree.get(category_id, {})
    children_ids = node.get('children', [])
    
    result = []
    for cid in children_ids:
        item_count = len(category_items.get(cid, []))
        # 计算包括子类目的总商品数
        total = _count_total_items(cid)
        if total > 0:  # 只返回有商品的
            result.append({
                'id': cid,
                'item_count': item_count,
                'total_items': total,
                'has_children': len(category_tree.get(cid, {}).get('children', [])) > 0
            })
    
    result.sort(key=lambda x: x['total_items'], reverse=True)
    return jsonify(result)


def _count_total_items(category_id):
    """递归计算类目及其所有子类目的商品总数"""
    count = len(category_items.get(category_id, []))
    node = category_tree.get(category_id, {})
    for child_id in node.get('children', []):
        count += _count_total_items(child_id)
    return count


@app.route('/api/category/<int:category_id>/items')
def get_category_items(category_id):
    """获取某个类目下的商品（包括子类目）"""
    if not init_done:
        init_system()
    
    # 收集该类目及所有子类目的商品
    all_items = []
    
    def collect_items(cid):
        items = category_items.get(cid, [])
        all_items.extend(items)
        node = category_tree.get(cid, {})
        for child_id in node.get('children', []):
            collect_items(child_id)
    
    collect_items(category_id)
    return jsonify(all_items)


@app.route('/api/category/<int:category_id>/path')
def get_category_path(category_id):
    """获取类目的完整路径（从根到当前）"""
    if not init_done:
        init_system()
    
    path = []
    cid = category_id
    while cid is not None and cid in category_tree:
        path.insert(0, cid)
        cid = category_tree[cid].get('parent')
    
    return jsonify(path)


@app.route('/api/item/<int:item_id>')
def get_item_info(item_id):
    """获取商品信息，包含完整类目路径"""
    if system is None:
        init_system()
    
    cat_info = system.cat_map.get(item_id, (None, None))
    cat_id = cat_info[0]
    
    # 获取类目路径
    path = []
    cid = cat_id
    while cid is not None and cid in category_tree:
        path.insert(0, cid)
        cid = category_tree[cid].get('parent')
    
    return jsonify({
        "id": item_id,
        "category": cat_id,
        "category_path": path
    })


@app.route('/api/predict/<string:model_type>/<int:item_id>')
def predict_model(model_type, item_id):
    if system is None:
        init_system()
    
    history = [item_id]
    result = {}
    
    if model_type == 'pop':
        rec_result = system.recommend_popularity(3, filter_items=history)
        rec_items = rec_result['items'] if isinstance(rec_result, dict) else rec_result
        result = {
            'recs': _enrich_recs(rec_items),
            'reason': '🔥 Everyone is buying! Site-wide popular product recommendations',
            'is_fallback': rec_result.get('is_fallback', False) if isinstance(rec_result, dict) else False,
            'fallback_reason': rec_result.get('fallback_reason') if isinstance(rec_result, dict) else None
        }
    elif model_type == 'itemcf':
        try:
            rec_result = system.recommend_itemcf(item_id, k=3)
            rec_items = rec_result['items'] if isinstance(rec_result, dict) else rec_result
            result = {
                'recs': _enrich_recs(rec_items),
                'reason': '📭 Users who bought this product also bought the following',
                'is_fallback': rec_result.get('is_fallback', False) if isinstance(rec_result, dict) else False,
                'fallback_reason': rec_result.get('fallback_reason') if isinstance(rec_result, dict) else None
            }
        except Exception as e:
            logging.error(f"ItemCF prediction failed: {e}")
            rec_result = system.recommend_popularity(3, filter_items=history)
            rec_items = rec_result['items'] if isinstance(rec_result, dict) else rec_result
            result = {
                'recs': _enrich_recs(rec_items),
                'reason': '🔥 Recommending popular products for you',
                'is_fallback': True,
                'fallback_reason': 'ItemCF model calculation exception'
            }
    elif model_type == 'als':
        rec_result = system.recommend_als(demo_user_id, k=3, current_items=history, boost_weight=3.0)
        rec_items = rec_result['items'] if isinstance(rec_result, dict) else rec_result
        result = {
            'recs': _enrich_recs(rec_items),
            'reason': '👤 Based on your browsing history, guessing what you might like'
        }
    elif model_type == 'transformer':
        rec_result = system.recommend_transformer(history, k=3)
        rec_items = rec_result['items'] if isinstance(rec_result, dict) else rec_result
        result = {
            'recs': _enrich_recs(rec_items),
            'reason': '🧠 Based on your shopping preferences, intelligent recommendations for you',
            'is_fallback': rec_result.get('is_fallback', False) if isinstance(rec_result, dict) else False,
            'fallback_reason': rec_result.get('fallback_reason') if isinstance(rec_result, dict) else None
        }
    elif model_type == 'lr':
        # 逻辑回归模型
        # 获取当前商品的类目
        cat_info = system.cat_map.get(item_id, (None, None))
        cat_id = cat_info[0] if cat_info else None
        rec_result = system.recommend_logistic_regression(item_id, k=3, category_id=cat_id)
        rec_items = rec_result['items'] if isinstance(rec_result, dict) else rec_result
        result = {
            'recs': _enrich_recs(rec_items),
            'reason': '📊 Logistic Regression model prediction: These products you are most likely to purchase',
            'is_fallback': rec_result.get('is_fallback', False) if isinstance(rec_result, dict) else False,
            'fallback_reason': rec_result.get('fallback_reason') if isinstance(rec_result, dict) else None
        }
    elif model_type == 'rf':
        # 随机森林模型
        cat_info = system.cat_map.get(item_id, (None, None))
        cat_id = cat_info[0] if cat_info else None
        rec_result = system.recommend_random_forest(item_id, k=3, category_id=cat_id)
        rec_items = rec_result['items'] if isinstance(rec_result, dict) else rec_result
        result = {
            'recs': _enrich_recs(rec_items),
            'reason': '🌲 Random Forest model prediction: Intelligent recommendations based on product features',
            'is_fallback': rec_result.get('is_fallback', False) if isinstance(rec_result, dict) else False,
            'fallback_reason': rec_result.get('fallback_reason') if isinstance(rec_result, dict) else None
        }
    else:
        return jsonify({"error": "Unknown model type"}), 400
    
    return jsonify(result)


def _enrich_recs(item_ids):
    """丰富推荐结果，加入类目路径"""
    data = []
    for iid in item_ids:
        cat_info = system.cat_map.get(iid, (None, None))
        cat_id = cat_info[0]
        
        # 获取类目路径
        path = []
        cid = cat_id
        while cid is not None and cid in category_tree:
            path.insert(0, cid)
            cid = category_tree[cid].get('parent')
        
        data.append({
            "id": iid,
            "category": cat_id,
            "category_path": path
        })
    return data


# ==================== 可视化 API ====================

@app.route('/api/viz/behavior_distribution')
def viz_behavior_distribution():
    if spark is None:
        init_system()
    
    try:
        events_df = spark.read.csv(EVENTS_PATH, header=True, inferSchema=True)
        behavior_counts = events_df.groupBy("event").count().collect()
        labels = [row['event'] for row in behavior_counts]
        values = [row['count'] for row in behavior_counts]
        return jsonify({"labels": labels, "values": values})
    except Exception as e:
        logging.error(f"viz_behavior_distribution error: {e}")
        return jsonify({"labels": ["view", "addtocart", "transaction"], "values": [100000, 20000, 5000]})


@app.route('/api/viz/top_items')
def viz_top_items():
    if system is None:
        init_system()
    
    try:
        top_20 = system.top_items[:20]
        labels = [f"Item {item}" for item in top_20]
        values = list(range(len(top_20), 0, -1))
        return jsonify({"labels": labels, "values": values})
    except Exception as e:
        logging.error(f"viz_top_items error: {e}")
        return jsonify({"labels": [], "values": []})


@app.route('/api/viz/timeline')
def viz_timeline():
    if spark is None:
        init_system()
    
    try:
        events_df = spark.read.csv(EVENTS_PATH, header=True, inferSchema=True)
        from pyspark.sql.functions import to_date, from_unixtime, count
        
        daily_counts = events_df \
            .withColumn("date", to_date(from_unixtime(F.col("timestamp")/1000))) \
            .groupBy("date") \
            .agg(count("*").alias("count")) \
            .orderBy("date") \
            .limit(30)
        
        rows = daily_counts.collect()
        labels = [str(row['date']) for row in rows]
        values = [row['count'] for row in rows]
        return jsonify({"labels": labels, "values": values})
    except Exception as e:
        logging.error(f"viz_timeline error: {e}")
        import datetime
        labels = [(datetime.date.today() - datetime.timedelta(days=i)).strftime("%Y-%m-%d") for i in range(10, 0, -1)]
        values = [random.randint(5000, 15000) for _ in range(10)]
        return jsonify({"labels": labels, "values": values})


# ==================== EDA 可视化 API ====================

@app.route('/api/viz/funnel')
def viz_funnel():
    """转化漏斗数据"""
    funnel_data = {
        'stages': ['View', 'Add to Cart', 'Transaction'],
        'visitors': [1404179, 37722, 11719],
        'conversion_rates': [100.0, 2.69, 31.07]  # Relative to previous step
    }
    return jsonify(funnel_data)


@app.route('/api/viz/hourly_distribution')
def viz_hourly_distribution():
    """每小时活跃度"""
    hourly_data = {
        'hours': list(range(24)),
        'total_events': [161755, 179611, 181166, 183324, 187890, 184272, 175931, 159052, 144278, 140673, 
                         145854, 150831, 147153, 119558, 76965, 43936, 25304, 17905, 16405, 20328, 31479, 
                         51084, 81813, 129074],
        'transactions': [1621, 2000, 1907, 1891, 1817, 1829, 1600, 1311, 1119, 1037, 1012, 836, 747, 747, 
                         477, 278, 106, 70, 57, 84, 103, 215, 455, 1138]
    }
    return jsonify(hourly_data)


@app.route('/api/viz/dau_trend')
def viz_dau_trend():
    """日活跃用户趋势"""
    dau_data = {
        'dates': ['2015-05-03', '2015-05-15', '2015-06-01', '2015-06-15', '2015-07-01', '2015-07-15', '2015-07-30', '2015-08-15', '2015-08-30', '2015-09-15'],
        'dau_values': [3334, 13307, 11075, 10214, 12331, 16679, 13689, 9953, 9289, 13550]
    }
    return jsonify(dau_data)


@app.route('/api/viz/visitor_engagement')
def viz_visitor_engagement():
    """活跃用户与孤立用户占比"""
    total_visitors = 1407580
    isolated_visitors = 1001591
    active_visitors = total_visitors - isolated_visitors
    
    engagement_data = {
        'labels': ['One-time Visitors', 'Returning/Active Visitors'],
        'values': [isolated_visitors, active_visitors],
        'percentages': [isolated_visitors / total_visitors * 100, active_visitors / total_visitors * 100]
    }
    return jsonify(engagement_data)


if __name__ == '__main__':
    start_init_async()
    app.run(host='0.0.0.0', port=5000)
