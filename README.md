# RetailRocket 电商推荐系统

这是一个基于 RetailRocket 电商数据集构建的智能推荐系统项目。项目整合了 **Hadoop (HDFS)**、**Apache Spark** 和 **PyTorch**，实现了从数据清洗、特征工程、多模型训练（传统机器学习 + 深度学习）到 Web 端在线演示的完整流水线。

## 📋 项目特性

- **多路召回**：集成 Popularity、ItemCF、ALS 和 Transformer 四种推荐算法
- **大数据处理**：使用 Spark 进行分布式数据清洗和特征工程
- **深度学习**：基于 Transformer 的序列推荐模型 (SASRec)
- **Web 演示**：Flask 后端 + HTML 前端，支持交互式推荐演示
- **优化改进**：前端页面拆分、模型预测优化、性能提升

## 📁 项目结构

### 核心文件

#### 数据处理
- `data_cleaning_hdfs.py` - 使用 Spark 清洗原始数据，存储到 HDFS
- `feature_engineering_spark.py` - 构建用户和商品特征，生成序列数据
- `generate_eda_charts.py` - 生成探索性数据分析图表

#### 模型训练
- `recommendation_models_spark.py` - 训练 Popularity、ItemCF、ALS 模型
- `train_transformer_recsys.py` - 训练 Transformer 推荐模型
- `test_classification_models.py` - 测试分类模型（可选）

#### 评估与预测
- `evaluate_four_models.py` - 评估四个模型的性能指标
- `evaluate_itemcf_model.py` - 专门评估 ItemCF 模型
- `evaluate_transformer_model.py` - 评估 Transformer 模型
- `predict_models.py` - 统一预测接口，加载所有模型

#### Web 服务
- `server.py` - Flask 后端服务，提供 REST API
- `spark_java8_fix.py` - Spark Java 版本兼容性修复

#### 其他
- `OPTIMIZATION_SUMMARY.md` - 项目优化总结文档
- `run_log.txt` - 运行日志
- `server.py` - Web 服务器启动脚本

### 数据文件夹
- `Retailrocket_dataset/` - 原始数据集（events.csv, item_properties 等）
- `cleaned_results/` - 清洗后的数据（events_cleaned, category_tree_cleaned 等）
- `analyze_charts/` - 数据分析图表
- `model_store_stage4/` - Spark 模型存储
- `model_store_stage5/` - 评估后的模型
- `model_store_transformer/` - Transformer 模型文件
- `saved_models/` - 保存的模型文件
- `model_eval_stage5/` - 模型评估结果
- `hive_ddl/` - Hive 数据定义脚本
- `metastore_db/` - Hive 元数据库
- `static/` - Web 静态资源（CSS, JS）
- `templates/` - HTML 模板文件
- `spark_env/` - Python 虚拟环境

## 🛠️ 技术栈

- **大数据框架**: Apache Spark (SQL & MLlib), Hadoop HDFS
- **深度学习**: PyTorch (Transformer/Attention)
- **Web 框架**: Flask
- **数据存储**: Hive, Parquet
- **编程语言**: Python 3.8+
- **其他工具**: Pandas, NumPy, Scikit-learn

## 🚀 安装与运行

### 环境要求

- Python 3.8+
- Apache Spark 3.x
- Hadoop HDFS
- PyTorch 1.9+
- Java 8 (兼容性修复)

### 安装步骤

1. **克隆仓库**
   ```bash
   git clone https://github.com/2023312146/A-recommendation-system-for-the-Retailrocket-e-commerce-website-based-on-Hadoop-Spark.git
   cd A-recommendation-system-for-the-Retailrocket-e-commerce-website-based-on-Hadoop-Spark
   ```

2. **配置环境**
   ```bash
   # 激活虚拟环境（如果需要）
   source spark_env/bin/activate
   
   # 安装依赖（如果有 requirements.txt）
   pip install -r requirements.txt
   ```

3. **启动 Hadoop 和 Spark 集群**
   确保 HDFS 和 Spark 集群正在运行。

### 使用指南

1. **数据清洗**
   ```bash
   spark-submit data_cleaning_hdfs.py
   ```

2. **特征工程**
   ```bash
   spark-submit feature_engineering_spark.py
   ```

3. **训练模型**
   ```bash
   # 训练传统模型
   spark-submit recommendation_models_spark.py
   
   # 训练深度学习模型
   python train_transformer_recsys.py
   ```

4. **评估模型**
   ```bash
   python evaluate_four_models.py
   ```

5. **启动 Web 服务**
   ```bash
   python server.py
   ```
   访问 `http://localhost:5000` 查看推荐演示。

## 📊 优化亮点

- **前端优化**: 页面拆分为首页、推荐页、可视化页，提升加载速度
- **模型优化**: 扩大热门商品范围，提高覆盖率
- **性能提升**: 使用分布式计算，处理大规模数据

## 🤝 贡献

欢迎提交 Issue 和 Pull Request 来改进项目。

## 📄 许可证

本项目仅供学习和研究使用。
