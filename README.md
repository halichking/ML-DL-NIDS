# 🛡️ 基于深度学习的网络入侵检测系统 (NIDS)
**无状态机器学习 vs 有状态深度学习的工程对比**

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

## 📌 项目简介
这是一个关于网络异常流量检测的实验项目。基于经典的 **NSL-KDD 数据集**，我动手跑了无状态的传统机器学习（逻辑回归 LR、随机森林 RF）和有状态的深度学习网络（基础 BiGRU、改进版 BiGRU-MLP），并对比了它们的检测能力。

除了拼跑分指标，这个项目还简单探讨了真实场景下“静态特征死记硬背”与“动态时序行为分析”的优缺点，并给简要出了模型在企业内网落地的旁路部署方案。

## ✨ 核心工程处理
* **特征重构 (Feature Engineering):** 没用简单的 LabelEncoder，而是全量上了 One-Hot 编码（将原始特征拉升到了 118 维），彻底消除深度学习对类别标签的“大小”误判，最后加上 MinMax 归一化。
* **时序切片 (Sliding Window):** 为了发挥 RNN 的优势，自己写了滑窗算法（步长 `10`），把原本一条条孤立的网络报文，打包成了 3D 的连续时序张量。为了提速，预处理后的特征直接被打包成了 `.npz` 格式缓存。
* **模型魔改 (BiGRU-MLP):** 在双向 GRU 后面接了一个“堆料”版的 MLP 分类头。在全连接层中穿插了 `BatchNorm1d` 和重度 `Dropout`（0.5/0.3），硬生生把过拟合压了下去。
* **落地部署设计 (Deployment):** 考虑到深度学习时间复杂度超高的推理延迟，如果在主干网串联部署会直接把网速卡死。因此项目中提出了基于核心交换机**端口镜像 (SPAN)** 的旁路部署 (Out-of-band) 拓扑方案。

## 📊 测试集对比结果

| 模型架构 | 准确率 (Accuracy) | F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (逻辑回归)** | 97.04% | 96.8% | 98.0% | 95.6% |
| **Basic BiGRU (基础单层)** | 98.17% | 98.0% | 98.9% | 97.2% |
| **BiGRU-MLP (高级有状态)** | **98.91%** | 98.8% | 99.0% | 98.6% |
| **Random Forest (随机森林)** | **99.68%** | 99.7% | 99.7% | 99.6% |

### 🛠️ 为什么随机森林分数最高，我们还要用深度学习？
*(对比图表详见 `main_process/figure/model_comparison.png`)*

![Model Comparison](./main_process/figure/model_comparison.png)

看上面的表格，随机森林 (RF) 拿到了 99.68% 的恐怖准确率。那深度学习是不是白搞了？
其实不然。RF 的高分是因为它“死记硬背”了测试集里的静态字节特征，这就像是开卷考试。但在真实的网络攻防里，黑客只要随便修改一下恶意载荷的包大小（零日变种），静态规则就会瞬间失效。

而 **BiGRU-MLP** 抓取的是这 10 个连续数据包的**行为序列上下文**。哪怕单个数据包的特征被伪装，它攻击的时序动作依旧会被模型揪出来。所以在应对未知变种攻击时，深度学习的鲁棒性和泛化能力远超机器学习。

## 📂 仓库目录说明
```text
📦 NIDS
 ┣ 📂 archive/              # 原始数据集存放处
 ┣ 📂 main_process/
 ┃ ┣ 📂 data/               # 存放提取的特征名及打包好的 .npz 训练缓存数据
 ┃ ┣ 📂 figure/             # 跑出来的混淆矩阵和交叉评估图表
 ┃ ┣ 📂 model/              # 保存的模型权重文件 (.pkl 和 .pth)
 ┃ ┣ 📜 prepare_data.py     # 数据清洗、归一化与特征打包脚本
 ┃ ┣ 📜 Logistic_Regression.py # 逻辑回归基线
 ┃ ┣ 📜 Random_Forest.py    # 随机森林脚本
 ┃ ┣ 📜 single_BiGRU.py     # 基础 BiGRU 训练脚本
 ┃ ┣ 📜 BiGRU_MLP.py        # 优化版 BiGRU-MLP 训练脚本
 ┃ ┗ 📜 model_comparison.py # 🌟 四个模型交叉对比画图与评估脚本
 ┣ 📜 .gitignore            # Git 忽略配置
 ┣ 📜 Report.pdf            # 🌟 报告
 ┗ 📜 README.md             # 本说明文档
```

> **📄 完整项目学术报告下载**
> 本项目的详细架构设计与底层理论推导（包括图文并茂的部署拓扑图），请直接查阅我的期末全英文工程报告：
> 👉 **[点击在线阅读完整报告 (PDF)](./Report.pdf)**

## 🚀 怎么跑这段代码

**1. 准备数据:**
去 Kaggle 下载 NSL-KDD 数据集（主要是 `Train_data.csv`），在项目根目录下建个文件夹叫 `archive` 并把数据丢进去。

**2. 跑预处理:**
进入主干目录，运行数据准备脚本：
```bash
cd main_process
python prepare_data.py
```
这步跑完，`data` 目录下会生成 `.npz` 格式的高速缓存数据，供后续模型极速加载。

**3. 训练模型:**
直接依次运行各个模型的脚本即可。训练好的权重会自动存入 `model/` 文件夹，对应的跑分图表会存入 `figure/` 文件夹。
```bash
python Logistic_Regression.py
python Random_Forest.py
python single_BiGRU.py
python BiGRU_MLP.py
```
这步跑完，`data` 目录下会生成 `.npz` 格式的高速缓存数据，供后续模型极速加载。

**4. 交叉对比:**
当四个模型都训练完毕且权重已保存后，运行交叉对比脚本生成最终的综合对比图表：
```bash
python model_comparison.py
```