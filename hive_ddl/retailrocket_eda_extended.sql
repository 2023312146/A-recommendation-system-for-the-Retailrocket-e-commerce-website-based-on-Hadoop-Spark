-- ============================================================
-- Retailrocket 深度 EDA 分析 (Data Exploration Analysis)
-- 涵盖质量检查、行为统计、路径分析与时间维度
-- ============================================================

USE retailrocket;

-- ============================================================
-- 2.1 数据质量检查
-- ============================================================

SELECT '=== 2.1 数据质量检查 ===' as section;

-- 2.1.1 空值比例 (Transaction ID)
-- 检查 transactionid 为空的比例（在 view 和 addtocart 事件中是预期的，但在 transaction 事件中不应为空）
SELECT 
    'Null Transaction ID Stats' as metric,
    SUM(CASE WHEN transactionid IS NULL THEN 1 ELSE 0 END) as null_count,
    COUNT(*) as total_count,
    ROUND(SUM(CASE WHEN transactionid IS NULL THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as null_percentage
FROM events_cleaned;

-- 检查 transaction 事件中是否有 transactionid 为空的情况（异常检测）
SELECT 
    'Abnormal Transactions (Null ID)' as metric,
    COUNT(*) as abnormal_count
FROM events_cleaned 
WHERE event = 'transaction' AND transactionid IS NULL;

-- 2.1.2 孤立用户与商品 (Long-tail / Cold start check)
-- 仅有一次交互的用户数量
SELECT 
    'Isolated Visitors (Only 1 interaction)' as metric,
    COUNT(*) as count
FROM (
    SELECT visitorid FROM events_cleaned GROUP BY visitorid HAVING COUNT(*) = 1
) t;

-- 仅被交互一次的商品数量
SELECT 
    'Isolated Items (Only 1 interaction)' as metric,
    COUNT(*) as count
FROM (
    SELECT itemid FROM events_cleaned GROUP BY itemid HAVING COUNT(*) = 1
) t;

-- ============================================================
-- 2.2 行为统计分析
-- ============================================================

SELECT '=== 2.2 Top-N 活跃用户 ===' as section;

-- Top 10 活跃用户 (按事件总量)
SELECT 
    visitorid, 
    COUNT(*) as event_count,
    SUM(CASE WHEN event='view' THEN 1 ELSE 0 END) as views,
    SUM(CASE WHEN event='addtocart' THEN 1 ELSE 0 END) as carts,
    SUM(CASE WHEN event='transaction' THEN 1 ELSE 0 END) as buys
FROM events_cleaned
GROUP BY visitorid
ORDER BY event_count DESC
LIMIT 10;

-- ============================================================
-- 2.3 用户行为路径分析 (扩展)
-- ============================================================

SELECT '=== 2.3 详细转化率分析 ===' as section;

-- 计算各阶段的具体转化率 (View -> AddToCart, AddToCart -> Transaction, View -> Transaction)
SELECT 
    views,
    carts,
    buys,
    ROUND(carts * 100.0 / views, 2) as view_to_cart_rate,
    ROUND(buys * 100.0 / carts, 2) as cart_to_buy_rate,
    ROUND(buys * 100.0 / views, 2) as overall_conversion_rate
FROM (
    SELECT 
        COUNT(DISTINCT CASE WHEN event = 'view' THEN visitorid END) as views,
        COUNT(DISTINCT CASE WHEN event = 'addtocart' THEN visitorid END) as carts,
        COUNT(DISTINCT CASE WHEN event = 'transaction' THEN visitorid END) as buys
    FROM events_cleaned
) t;

-- ============================================================
-- 2.4 时间维度分析
-- ============================================================

SELECT '=== 2.4.1 DAU (日活跃用户) ===' as section;

-- 每日 DAU 趋势
SELECT 
    substr(datetime_str, 1, 10) as log_date,
    COUNT(DISTINCT visitorid) as dau,
    COUNT(*) as event_count
FROM events_cleaned
GROUP BY substr(datetime_str, 1, 10)
ORDER BY log_date;

SELECT '=== 2.4.2 行为高峰时段 (每小时分布) ===' as section;

-- 每小时活跃度热力分布
SELECT 
    substr(datetime_str, 12, 2) as hour_of_day,
    COUNT(*) as total_events,
    COUNT(CASE WHEN event='transaction' THEN 1 END) as transactions
FROM events_cleaned
GROUP BY substr(datetime_str, 12, 2)
ORDER BY hour_of_day;
