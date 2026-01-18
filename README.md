# RetailRocket 智能推荐系统 (Spark + PyTorch)

这是一个基于 RetailRocket 电商数据集构建的多路召回推荐系统。项目整合了 **Hadoop (HDFS)**、**Spark** 和 **PyTorch**，实现了从数据清洗、特征工程、多模型训练（传统机器学习 + 深度学习）到 Web 端在线演示的完整流水线。

## 📁 核心文件结构

### 1. 数据处理层 (Data Processing)
- [**data_cleaning_hdfs.py**](data_cleaning_hdfs.py): 
  - 通过 Spark 读取原始 CSV 数据。
  - 清洗并处理时间戳，生成 `events_cleaned` 等标准化数据。
  - 将清洗后的结果存储至 HDFS (`/cleaned_results`)。
- [**feature_engineering_spark.py**](feature_engineering_spark.py):
  - 构建用户特征（如活跃时间段 `preferred_hour`、最近交互）。
  - 构建商品特征（转化率、热度）。
  - 生成用于深度学习的序列特征（最近50次行为序列）。

### 2. 模型训练层 (Model Training)
- [**recommendation_models_spark.py**](recommendation_models_spark.py):
  - **Popularity**: 统计全网最热商品作为冷启动基线。
  - **ItemCF**: 基于共现矩阵（Co-occurrence）计算商品相似度。
  - **ALS**: 使用 Spark MLlib 进行矩阵分解，挖掘隐式反馈。
  - 训练完成后将模型导出并从 HDFS 同步至本地 `model_store_stage4/`。
- [**train_transformer_recsys.py**](train_transformer_recsys.py):
  - 实现 **SASRec (Self-Attentive Sequential Recommendation)** 模型。
  - 使用 PyTorch 构建 Transformer 架构，捕捉用户行为的长短期依赖。
  - 采用 Leave-One-Out 策略进行训练验证，保存为 `.pt` 文件。

### 3. 评估与预测层 (Evaluation & Serving)
- [**evaluate_models_stage5.py**](evaluate_models_stage5.py):
  - 离线评估脚本。按照时间切分训练/测试集。
  - 计算各模型指标：Precision@K, Recall@K, NDCG@K, HitRate。
- [**predict_models.py**](predict_models.py):
  - 封装了 `PredictorSystem` 类。
  - 统一加载 Popularity, ItemCF, ALS, Transformer 四个模型。
  - 提供统一的预测接口。
- [**server.py**](server.py):
  - 基于 Flask 的 Web 后端服务。
  - 提供 REST API (`/api/predict/...`) 供前端调用。
- [**templates/index.html**](templates/index.html):
  - 交互式 Web 前端演示页面，可视化不同算法的推荐结果差异。

## 🚀 快速运行指南

1. **环境准备**: 确保 Hadoop 和 Spark 集群已启动，PyTorch 环境已配置。
2. **数据清洗**:
   ```bash
   spark-submit data_cleaning_hdfs.py
   ```
3. **特征工程**:
   ```bash
   spark-submit feature_engineering_spark.py
   ```
4. **模型训练**:
   ```bash
   # 训练 Spark 传统模型
   spark-submit recommendation_models_spark.py
   # 训练 Transformer 深度模型
   python3 train_transformer_recsys.py
   ```
5. **启动演示服务**:
   ```bash
   python3 server.py
   ```
   访问 `http://localhost:5000` 查看推荐效果。

## 🛠️ 技术栈
- **大数据**: Apache Spark (SQL & MLlib), Hadoop HDFS
- **深度学习**: PyTorch (Transformer/Attention)
- **Web 服务**: Flask
- **语言**: Python 3.8+
