# Python 机器学习课程大作业合集（python-ml-homework）

本仓库收录了机器学习 / 数据科学课程的大作业与实验项目，内容涵盖 **深度学习图像分类、客户价值分析、时间序列预测、气候数据分析以及计算机视觉手势交互**。仓库仅保留源代码、Jupyter Notebook 与结果图，数据集、离线安装包等大文件已通过 `.gitignore` 排除。

## 目录结构

```text
dazuoye/
├── rfm/                               # RFM 客户价值分析与 K-Means 客户分群
│   └── rfm.ipynb
├── 水果与蔬菜分类系统/                 # PyTorch 卷积神经网络水果蔬菜分类
│   ├── 水果.ipynb
│   └── results/                       # 数据增强、特征图、样例图
├── 蔬菜/                               # Keras/TensorFlow CNN 图像分类练习
│   └── 卷积.ipynb
├── 海洋/                               # LSTM 海浪时间序列预测
│   ├── 1.ipynb
│   ├── full.py
│   └── Coastal Data System - Waves (Mooloolaba) 01-2017 to 06 - 2019.csv
├── 厄尔尼诺/                           # xarray 气候数据分析
│   └── 1.ipynb
└── 实战项目1：AI 手势虚拟拖拽方块/      # OpenCV + MediaPipe 手势交互
    ├── demo.py
    ├── demo_full.py
    └── *.png
```

## 项目详解

### 1. 水果与蔬菜分类系统（PyTorch CNN）

- **文件**：`水果与蔬菜分类系统/水果.ipynb`、`水果与蔬菜分类系统/results/`
- **任务**：对水果与蔬菜图片进行多分类。
- **实现要点**：
  - 使用 PyTorch 自定义 `FruitVegDataset`（继承 `Dataset`）与 `DataLoader` 构建数据管道；
  - `torchvision.transforms` 完成缩放、归一化与数据增强，`show_augmentations()` 可视化增强效果；
  - 自定义 `ConvBlock` 堆叠卷积神经网络，完成训练、验证与特征图可视化；
  - `set_seed()` 固定随机种子保证实验可复现。
- **结果图**：`results/sample_images.png`（样例图）、`results/augmentations.png`（数据增强）、`results/feature_maps.png`（特征图）。
- **数据集**：Fruits and Vegetables Image Recognition Dataset（约 36 类，`train / validation / test` 目录结构，约 2 GB），**未上传**。下载后放到 `水果与蔬菜分类系统/Fruits and Vegetables Image Recognition Dataset/` 即可运行（如路径不同请修改 Notebook 中的 `data_path`）。

### 2. 蔬菜图像分类（Keras / TensorFlow CNN）

- **文件**：`蔬菜/卷积.ipynb`
- **任务**：使用卷积神经网络完成蔬菜图像分类练习。
- **实现要点**：`tensorflow.keras.preprocessing.image.ImageDataGenerator` 读取并增强图片，`Sequential / Model` + `Conv2D` 搭建 CNN，配合 `seaborn / matplotlib` 做数据分析与结果可视化。

### 3. RFM 客户价值分析

- **文件**：`rfm/rfm.ipynb`
- **任务**：基于在线零售交易数据做客户价值分层。
- **实现要点**：
  - 数据清洗：处理缺失值、`Customer ID` 类型转换、`Price` 转浮点、计算总金额；
  - 计算 Recency / Frequency / Monetary 指标（`get_f()`、`get_T()` 等函数），使用 `MinMaxScaler` 标准化；
  - 使用 `sklearn.cluster.KMeans` 对客户聚类，结合 Plotly / Matplotlib 可视化不同客户群体特征。
- **数据集**：`rfm/online_retail_listing.csv`（约 85 MB，Online Retail 交易数据），**未上传**，可从 UCI Machine Learning Repository 或 Kaggle 获取。

### 4. 海洋波浪 LSTM 时间序列预测

- **文件**：`海洋/1.ipynb`、`海洋/full.py`、`海洋/Coastal Data System - Waves (Mooloolaba) 01-2017 to 06 - 2019.csv`
- **任务**：基于海岸波浪观测数据做时间序列预测。
- **实现要点**：
  - 读取 Mooloolaba 海岸 2017-01 至 2019-06 的波浪观测数据，做数据分布可视化与相关性热图；
  - `MinMaxScaler` 标准化后通过 `prepare_data()` 构造滑动窗口序列；
  - 定义 `LSTMModel`（PyTorch `nn.Module`），`train_model()` 训练、`evaluate_model()` 评估、`calculate_rmse()` 计算 RMSE；
  - `full.py` 为整理后的完整可执行脚本。

### 5. 厄尔尼诺气候数据分析

- **文件**：`厄尔尼诺/1.ipynb`
- **任务**：厄尔尼诺相关气候数据的下载与分析。
- **实现要点**：使用 `wget` 下载公开气候数据，借助 `xarray` 读取 NetCDF 网格数据，对海表温度等变量做切片、统计与可视化分析。

### 6. AI 手势虚拟拖拽方块

- **文件**：`实战项目1：AI 手势虚拟拖拽方块/demo.py`、`demo_full.py`
- **任务**：通过摄像头识别手势，在画面中虚拟拖拽、缩放方块。
- **实现要点**：
  - OpenCV 读取摄像头视频流，MediaPipe Hands 检测 21 个手部关键点；
  - `demo.py`：基础演示，读取视频流、初始化方块位置并根据食指/拇指位置实现简单拖拽；
  - `demo_full.py`：完整版，包含 `SquareManager`（方块创建、显示、碰撞检测、拉伸/更新）与 `HandControlVolume`（手势识别与交互控制），并加入帧率控制与平滑处理；
  - 示意图：`hand_landmarks.png`、`勾股定理.png`、`跟随移动算法.png`。
- **离线安装包**：`mediapipe离线安装包/` 下 3 个 `.whl`（Windows / macOS / Linux，约 110 MB）**未上传**，可直接执行 `pip install mediapipe`。

## 环境依赖

建议使用 Python 3.8+（部分 Notebook 在 Windows + CUDA 环境编写）：

```bash
pip install numpy pandas matplotlib seaborn plotly scikit-learn
pip install torch torchvision
pip install tensorflow keras
pip install opencv-python mediapipe
pip install xarray netCDF4 wget
```

如需 GPU 加速，请根据本机 CUDA 版本安装对应的 PyTorch / TensorFlow。

## 运行方式

```bash
git clone https://github.com/Huangzhongqi978/python-ml-homework.git
cd python-ml-homework
jupyter lab        # 或 jupyter notebook
```

按需打开各子目录中的 `.ipynb`，或直接运行 `python 海洋/full.py`、`python 实战项目1：AI 手势虚拟拖拽方块/demo.py`。若移动了数据文件位置，请同步修改脚本/Notebook 中的路径。

## 数据与模型说明

以下大文件未纳入版本控制（已在 `.gitignore` 中配置）：

| 路径 | 大小 | 说明 |
|---|---|---|
| `水果与蔬菜分类系统/Fruits and Vegetables Image Recognition Dataset/` | 约 2.0 GB | 水果蔬菜分类图片数据集 |
| `rfm/online_retail_listing.csv` | 约 85 MB | Online Retail 交易数据 |
| `实战项目1：AI 手势虚拟拖拽方块/mediapipe离线安装包/` | 约 110 MB | MediaPipe 离线 wheel 安装包 |
| `.idea/`、`__pycache__/`、`*.log` | — | IDE 配置与缓存 |

克隆仓库后如需要完整复现实验，请按上文说明自行下载对应数据集并放到指定目录。

## 说明

- 本仓库内容为课程学习与大作业实践整理，仅供学习交流使用。
- 如发现 Notebook 中的本地路径（如 `C:\Users\...`）与你的环境不一致，请改为相对路径或实际路径。
