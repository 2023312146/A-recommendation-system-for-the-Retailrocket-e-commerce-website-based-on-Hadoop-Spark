-- ============================================================
-- Retailrocket 清洗后数据表定义 (DDL)
-- ============================================================

USE retailrocket;

-- 1. 清洗后的 events 表
-- 对应 HDFS: /user/hduser/retailrocket/cleaned_results/events_cleaned
DROP TABLE IF EXISTS events_cleaned;
CREATE EXTERNAL TABLE events_cleaned (
  `timestamp`     BIGINT,
  `visitorid`     INT,
  `event`         STRING,
  `itemid`        INT,
  `transactionid` INT,
  `datetime_str`  STRING
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 'hdfs://node01:9000/user/hduser/retailrocket/cleaned_results/events_cleaned'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 2. 原始 item_properties (两个部分合并)
-- 简单起见，我们创建一个视图或合并表来查询
-- 这里先定义原始表
DROP TABLE IF EXISTS item_properties_part1_raw;
CREATE EXTERNAL TABLE item_properties_part1_raw (
  `timestamp` BIGINT,
  `itemid`    BIGINT,
  `property`  STRING,
  `value`     STRING
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 'hdfs://node01:9000/user/hduser/retailrocket/item_properties_part1'
TBLPROPERTIES ('skip.header.line.count'='1');

DROP TABLE IF EXISTS item_properties_part2_raw;
CREATE EXTERNAL TABLE item_properties_part2_raw (
  `timestamp` BIGINT,
  `itemid`    BIGINT,
  `property`  STRING,
  `value`     STRING
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 'hdfs://node01:9000/user/hduser/retailrocket/item_properties_part2'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 创建一个联合视图，方便统一查询 item_properties
DROP VIEW IF EXISTS item_properties_view;
CREATE VIEW item_properties_view AS
SELECT * FROM item_properties_part1_raw
UNION ALL
SELECT * FROM item_properties_part2_raw;

-- 3. category_tree 表
DROP TABLE IF EXISTS category_tree_raw;
CREATE EXTERNAL TABLE category_tree_raw (
  `categoryid` INT,
  `parentid`   INT
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 'hdfs://node01:9000/user/hduser/retailrocket/category_tree'
TBLPROPERTIES ('skip.header.line.count'='1');
