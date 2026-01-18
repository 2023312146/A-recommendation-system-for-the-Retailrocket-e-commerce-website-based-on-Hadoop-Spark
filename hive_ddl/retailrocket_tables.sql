CREATE DATABASE IF NOT EXISTS retailrocket;
USE retailrocket;

-- events 表：原 CSV 列头 visitorid,event,itemid,timestamp,transactionid
-- 这里把字段名 timestamp 改成 ts，避免与保留字冲突
DROP TABLE IF EXISTS events_raw;
CREATE EXTERNAL TABLE events_raw (
  visitorid      BIGINT,
  event          STRING,
  itemid         BIGINT,
  ts             BIGINT,
  transactionid  BIGINT
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 'hdfs://node01:9000/user/hduser/retailrocket/events'
TBLPROPERTIES ('skip.header.line.count'='1');

-- item_properties_part1
DROP TABLE IF EXISTS item_properties_part1_raw;
CREATE EXTERNAL TABLE item_properties_part1_raw (
  itemid    BIGINT,
  ts        BIGINT,
  property  STRING,
  value     STRING
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 'hdfs://node01:9000/user/hduser/retailrocket/item_properties_part1'
TBLPROPERTIES ('skip.header.line.count'='1');

-- item_properties_part2
DROP TABLE IF EXISTS item_properties_part2_raw;
CREATE EXTERNAL TABLE item_properties_part2_raw (
  itemid    BIGINT,
  ts        BIGINT,
  property  STRING,
  value     STRING
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 'hdfs://node01:9000/user/hduser/retailrocket/item_properties_part2'
TBLPROPERTIES ('skip.header.line.count'='1');

-- category_tree
DROP TABLE IF EXISTS category_tree_raw;
CREATE EXTERNAL TABLE category_tree_raw (
  categoryid BIGINT,
  parentid   BIGINT
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 'hdfs://node01:9000/user/hduser/retailrocket/category_tree'
TBLPROPERTIES ('skip.header.line.count'='1');

-- 简单验证行数
SELECT 'events_raw' AS table_name, COUNT(*) AS cnt FROM events_raw;
SELECT 'item_properties_part1_raw' AS table_name, COUNT(*) AS cnt FROM item_properties_part1_raw;
SELECT 'item_properties_part2_raw' AS table_name, COUNT(*) AS cnt FROM item_properties_part2_raw;
SELECT 'category_tree_raw' AS table_name, COUNT(*) AS cnt FROM category_tree_raw;
