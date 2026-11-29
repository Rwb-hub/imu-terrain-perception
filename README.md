# 移动机器人本体多通道 IMU 时频特征融合与地面材质感知

> **IMU-Based Terrain Perception & Adaptive Navigation Control for Mobile Robots**

本项目基于移动机器人机载 **10 通道惯性测量单元（IMU）** 时序信号（四元数姿态 `orientation_X/Y/Z/W`、三轴角速度 `angular_velocity_X/Y/Z`、三轴线加速度 `linear_acceleration_X/Y/Z`），实现了一套面向边缘算力受限平台的**地面材质识别与自适应导航控制方法**。无需双目视觉或高线束激光雷达，即可在连续巡航场景下完成 9 类地面材质（混凝土、木地板、光滑瓷砖、地毯、软 PVC 等）的高精度分类与控制律抖振抑制。

---

## 核心算法流程

整体方法分为六个步骤（对应代码 [`robot_imu_terrain_perception.py`](robot_imu_terrain_perception.py)）：

1. **步骤一：数据预处理与瞬态尖峰抑制**  
   对 `128` 步滑动窗口下的 10 通道 IMU 原始张量执行四元数单位模长归一化（约束至 $SO(3)$ 单位超球面），并基于中位绝对偏差（MAD）准则与滑动中值滤波抑制瓷砖接缝或电磁毛刺引起的瞬态冲击噪点（真实数据集共抑制 `15,409` 处异常尖峰）。
2. **步骤二：物理姿态解耦与合成动力学模长构造**  
   将四元数解耦为 Z-Y-X 欧拉角（滚转角 $\phi$、俯仰角 $\theta$、偏航角 $\psi$），并构造旋转不变的合成角速度模长 $\|\boldsymbol{\omega}(t)\|$ 与合成线加速度模长 $\|\mathbf{a}(t)\|$，将原始 10 通道扩展为 15 通道物理信号。
3. **步骤三：多尺度时频域特征提取**  
   在 128 步时序窗口上提取时域统计/动态变化特征及去直流实数 FFT 频域能量分布与主频幅值特征，构建 **90 维**候选特征池。
4. **步骤四：MI + RFE 联合特征约减**  
   采用等频分箱离散互信息（MI）结合多分类岭判别递归特征消除（RFE）剔除共线冗余通道，将特征维度由 90 维压缩至 **20 维**（压缩率 `77.8%`）。
5. **步骤五：PCA 主成分与二维流形状态空间验证**  
   对 20 维精简特征执行 Z-score 标准化与 SVD 主成分分析（前 3 个主成分累计方差贡献率达 **93.48%**），并通过 t-SNE / 核 PCA 二维流形映射验证类间可分性。
6. **步骤六：正则化分类建模与自适应控制律映射**  
   采用二阶正则化梯度提升树（XGBoost / Newton GBDT）与双隐藏层 MLP 进行 9 类地面材质识别，结合状态滞环防抖机制与分段摩擦/阻尼特性表映射至巡航速度系数及步态/阻抗控制律。

<p align="center">
  <img src="figures/fig1_flowchart.png" width="90%" alt="算法整体流程图">
</p>

---

## 数据集说明与下载链接

由于原始数据集体积较大，本仓库仅保留轻量级样本文件（`data_raw_imu_sample.csv`、`data_processed_features.csv`），完整原始数据集请通过以下官方开源渠道获取：

1. **主实验数据集：Kaggle CareerCon 2019 - Help Navigate Robots**  
   - 官方页面：<https://www.kaggle.com/competitions/career-con-2019/data>  
   - 数据规模：包含 3,810 条训练序列（每条 128 步，共 487,680 行），涵盖 `concrete`、`soft_pvc`、`wood`、`tiled`、`fine_concrete`、`hard_tiles_large_space`、`soft_tiles`、`carpet`、`hard_tiles` 共 9 类地面材质标签。  
   - 使用方式：从 Kaggle 下载 `X_train.csv` 与 `y_train.csv` 并置于项目根目录即可直接加载；若本地未放置原始 CSV，脚本将自动启用内置的 **高保真 10 通道 IMU 物理仿真器** 运行完整流程。
2. **补充对照开源数据集（UCI Machine Learning Repository）**  
   - Wall-Following Robot Navigation Data (ID: 194, CC BY 4.0)：<https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data>  
   - DOI：<https://doi.org/10.24432/C57C8W>
3. **相关技术参考**  
   - Career-Con 2019 IMU 特征工程解析：<https://medium.com/@uttamgondaliya1/career-con-2019-help-navigate-robots-ccdfb2fcd9d9>  
   - 移动机器人传感器机器学习参考仓库：<https://github.com/Preritsangwan17/wall-following-robot-ml>  
   - 基准研究论文（arXiv）：<https://arxiv.org/pdf/1912.11856>

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 注：`scikit-learn` 与 `xgboost` 为可选增强依赖；若当前环境未安装，`robot_imu_terrain_perception.py` 会自动无缝回退至内置的 RBF-Kernel PCA 流形映射与纯 NumPy 实现的二阶牛顿正则化 GBDT。

### 2. 运行主程序

```bash
python robot_imu_terrain_perception.py
```

运行后将自动完成数据加载/清洗、90 维特征构造、MI+RFE 约减、PCA/流形降维、模型对比评估，并在 `figures/` 目录下生成 5 张分析图与 `experiment_metrics.json`，同时导出样例数据集 `data_raw_imu_sample.csv` 与 `data_processed_features.csv`。

---

## 实验结果对比（Kaggle CareerCon 2019）

按采集会话（`group_id`）分段划分 80% 训练集与 20% 连续巡航测试集（792 条测试序列，覆盖全部 9 类地面材质），对比结果见 [`figures/experiment_metrics.json`](figures/experiment_metrics.json) 与 [`run_log_real2.txt`](run_log_real2.txt)：

| 实验方案与特征维度 | 特征维数 | 测试准确率 (%) | 宏平均 F1 (%) | 感知抖振率 (%) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| 传统线性分类基线（原始 10 通道均值） | 10 | 31.06 | 13.97 | 31.51 |
| 浅层神经网络 MLP（原始 10 通道均值） | 10 | 67.17 | 57.92 | 43.97 |
| 时频融合精简特征 + 双层 MLP | 20（压缩 77.8%） | 78.16 | 71.95 | 33.42 |
| **时频融合精简特征 + XGBoost/GBDT（本方案）** | **20（压缩 77.8%）** | **82.07** | **76.05** | **28.22** |

### 可视化分析预览

| 典型地面材质时频特征对比 | 通道共线性与 MI+RFE Top-15 特征 |
| :---: | :---: |
| <img src="figures/fig2_imu_signals.png" width="100%"> | <img src="figures/fig3_feature_selection.png" width="100%"> |

| PCA 方差贡献率与二维流形聚类 | 模型综合对比与 9 类混淆矩阵 |
| :---: | :---: |
| <img src="figures/fig4_dim_reduction.png" width="100%"> | <img src="figures/fig5_model_comparison.png" width="100%"> |

---

## 仓库目录结构

```text
.
├── robot_imu_terrain_perception.py   # 核心算法主程序（预处理、特征融合/约减、降维、建模与绘图）
├── data_raw_imu_sample.csv           # 原始 10 通道 IMU 样例数据（前 5 条序列 × 128 帧）
├── data_processed_features.csv       # MI+RFE 筛选后的 20 维精简时频特征样例（前 200 条序列）
├── figures/
│   ├── experiment_metrics.json       # 实验评估指标与混淆矩阵 JSON 记录
│   ├── fig1_flowchart.png            # 算法整体流程图
│   ├── fig2_imu_signals.png          # 典型地面材质 Z 轴加速度时域与 FFT 频谱对比
│   ├── fig3_feature_selection.png    # 10 通道相关性热力图与 Top-15 核心特征重要性
│   ├── fig4_dim_reduction.png        # PCA 累计方差贡献率与二维流形聚类分布
│   └── fig5_model_comparison.png     # 不同方案性能对比与 9 类材质混淆矩阵
├── run_log_real2.txt                 # 在 Kaggle 真实数据集上的完整运行日志
├── requirements.txt                  # Python 依赖清单
├── .gitignore                        # Git 忽略规则（排除大数据集与个人报告文档）
└── LICENSE                           # MIT 开源协议
```

---

## License

本项目采用 [MIT License](LICENSE) 开源。
