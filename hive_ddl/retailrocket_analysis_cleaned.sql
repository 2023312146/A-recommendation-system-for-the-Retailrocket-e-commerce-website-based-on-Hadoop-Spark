-- ============================================================
-- Retailrocket 综合数据分析 (基于清洗后的数据)
-- ============================================================

USE retailrocket;

-- 1. 基础数据统计
SELECT 'Total Events' as metric, COUNT(*) as value FROM events_cleaned
UNION ALL
SELECT 'Unique Visitors', COUNT(DISTINCT visitorid) FROM events_cleaned
UNION ALL
SELECT 'Unique Items Viewed', COUNT(DISTINCT itemid) FROM events_cleaned;

-- 2. 交互类型分布 (View/AddToCart/Transaction)
SELECT 
    event, 
    COUNT(*) as count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) as percentage
FROM events_cleaned
GROUP BY event
ORDER BY count DESC;

-- 3. 热门商品 Top 10 (浏览量最多)
SELECT 
    itemid, 
    COUNT(*) as views
FROM events_cleaned
WHERE event = 'view'
GROUP BY itemid
ORDER BY views DESC
LIMIT 10;

-- 4. 转化漏斗分析 (View -> AddToCart -> Transaction)
-- 基于独立用户数
SELECT 
    COUNT(DISTINCT CASE WHEN event = 'view' THEN visitorid END) as visitors_viewed,
    COUNT(DISTINCT CASE WHEN event = 'addtocart' THEN visitorid END) as visitors_added_to_cart,
    COUNT(DISTINCT CASE WHEN event = 'transaction' THEN visitorid END) as visitors_purchased
FROM events_cleaned;

-- 5. 热门类别分析 (需要关联 Item Properties)
-- 注意：item_properties 表中 property='categoryid' 的记录包含了类别信息
SELECT 
    CAST(p.value AS INT) as category_id,
    COUNT(e.event) as event_count
FROM events_cleaned e
JOIN item_properties_view p ON e.itemid = p.itemid
WHERE p.property = 'categoryid'
GROUP BY CAST(p.value AS INT)
ORDER BY event_count DESC
LIMIT 10;

-- 6. 类别层级分析 (Top 5 类别及其父类别)
-- 关联 category_tree 获取父类别信息
WITH TopCategories AS (
    SELECT 
        CAST(p.value AS INT) as category_id,
        COUNT(e.event) as event_count
    FROM events_cleaned e
    JOIN item_properties_view p ON e.itemid = p.itemid
    WHERE p.property = 'categoryid'
    GROUP BY CAST(p.value AS INT)
    ORDER BY event_count DESC
    LIMIT 5
)
SELECT 
    tc.category_id,
    c.parentid as parent_category_id,
    tc.event_count
FROM TopCategories tc
LEFT JOIN category_tree_raw c ON tc.category_id = c.categoryid
ORDER BY tc.event_count DESC;

