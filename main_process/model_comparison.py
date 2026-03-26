import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ==========================================
# 1. 直接加载统一划分好的测试集 (秒级加载，绝对公平)
# ==========================================
print(">>> 1. 正在加载预处理好的测试集数据...")

if not os.path.exists('./data/processed_data.npz'):
    raise FileNotFoundError("错误：找不到预处理数据，请先运行 prepare_data.py！")

data = np.load('./data/processed_data.npz')
X_test_ml = data['X_test_2d']
X_test_dl = data['X_test_3d']
y_test = data['y_test']

# 准备深度学习的 DataLoader
test_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_test_dl), torch.LongTensor(y_test)),
    batch_size=64,
    shuffle=False
)

# ==========================================
# 2. 定义 PyTorch 模型的“骨架” (加载权重必备)
# ==========================================
# 动态获取经过独热编码后的输入维度
INPUT_DIM = X_test_dl.shape[2]
HIDDEN_DIM = 64
NUM_LAYERS = 2
OUTPUT_DIM = 2
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class BiGRU_Basic(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(HIDDEN_DIM * 2, OUTPUT_DIM)

    def forward(self, x):
        h0 = torch.zeros(NUM_LAYERS * 2, x.size(0), HIDDEN_DIM).to(x.device)
        out, h_n = self.gru(x, h0)
        return self.fc(torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1))


class BiGRU_MLP(nn.Module):
    def __init__(self):
        super(BiGRU_MLP, self).__init__()
        # 这里的参数必须和你训练时一模一样
        self.gru = nn.GRU(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS, batch_first=True, bidirectional=True, dropout=0.2)

        # 保持与训练代码一致的 Sequential
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_DIM * 2, HIDDEN_DIM),  # 0
            nn.BatchNorm1d(HIDDEN_DIM),  # 1
            nn.ReLU(),  # 2
            nn.Dropout(0.5),  # 3
            nn.Linear(HIDDEN_DIM, 32),  # 4
            nn.BatchNorm1d(32),  # 5
            nn.ReLU(),  # 6
            nn.Dropout(0.3),  # 7
            nn.Linear(32, OUTPUT_DIM)  # 8
        )

    def forward(self, x):
        device = x.device
        h0 = torch.zeros(NUM_LAYERS * 2, x.size(0), HIDDEN_DIM).to(device)
        out, h_n = self.gru(x, h0)
        # 拼接双向最后一步的状态
        final_feature = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        return self.classifier(final_feature)


# ==========================================
# 3. 直接加载预训练模型并进行预测 (秒级响应)
# ==========================================
print(">>> 2. 正在加载本地模型并执行预测...")
results = {}

# 加载并预测 ML 模型
try:
    lr_model = joblib.load('./model/lr_model.pkl')
    rf_model = joblib.load('./model/rf_model.pkl')
    y_pred_lr = lr_model.predict(X_test_ml)
    y_pred_rf = rf_model.predict(X_test_ml)
except FileNotFoundError:
    print("错误：找不到 pkl 文件，请确保你已经先运行了 ML 的保存代码！")


# 加载并预测 DL 模型
def predict_dl(model_class, path):
    model = model_class().to(device)
    model.load_state_dict(torch.load(path))
    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch_X, _ in test_loader:
            outputs = model(batch_X.to(device))
            _, preds = torch.max(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
    return np.array(all_preds)


try:
    y_pred_basic = predict_dl(BiGRU_Basic, './model/bigru_basic.pth')
    y_pred_mlp = predict_dl(BiGRU_MLP, './model/bigru_mlp.pth')
except FileNotFoundError:
    print("错误：找不到 pth 文件，请确保你已经先运行了 DL 的保存代码！")

# ==========================================
# 4. 计算指标与可视化对比 (新增标注数值功能)
# ==========================================
print(">>> 3. 正在生成交叉评估图表...")


def get_metrics(y_true, y_pred):
    return [
        accuracy_score(y_true, y_pred) * 100,
        f1_score(y_true, y_pred) * 100,
        precision_score(y_true, y_pred) * 100,
        recall_score(y_true, y_pred) * 100
    ]


results['Logistic Regression'] = get_metrics(y_test, y_pred_lr)
results['Random Forest'] = get_metrics(y_test, y_pred_rf)
results['BiGRU (Basic)'] = get_metrics(y_test, y_pred_basic)
results['BiGRU-MLP (Adv)'] = get_metrics(y_test, y_pred_mlp)

metrics_names = ['Accuracy', 'F1-Score', 'Precision', 'Recall']

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
sns.set_theme(style="whitegrid")


# 新增一个函数，用于在柱状图上标注数值
def add_labels(ax):
    for rect in ax.patches:
        height = rect.get_height()
        # 在柱子上方标注数值，保留一位小数
        ax.annotate(f'{height:.1f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 垂直偏移 3 个点
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')


def plot_group(ax, model_keys, title, palette, with_labels=False):
    x = np.arange(len(metrics_names))
    width = 0.35
    for i, key in enumerate(model_keys):
        offset = width * i - width / 2 if len(model_keys) == 2 else width * (i - 1.5)
        w = width if len(model_keys) == 2 else 0.2
        ax.bar(x + offset, results[key], w, label=key, color=sns.color_palette(palette)[i * 2])

    ax.set_ylabel('Percentage (%)')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    # 修改图例位置到右下角
    ax.legend(loc='lower right')
    ax.set_ylim(80, 102)  # 设置一个共同的 Y 轴范围，方便对比且给标注腾出空间

    # 如果需要，添加数值标注
    if with_labels:
        add_labels(ax)


# 前两张图添加数值标注，并调整图例
plot_group(axes[0], ['Logistic Regression', 'Random Forest'], '1. Machine Learning Comparison', 'Oranges',
           with_labels=True)
plot_group(axes[1], ['BiGRU (Basic)', 'BiGRU-MLP (Adv)'], '2. Deep Learning Comparison', 'Blues', with_labels=True)

# 第三张图保持原样（不加数值标注，图例已在右下角）
x_all = np.arange(len(metrics_names))
width_all = 0.2
colors = ['#f4a261', '#e76f51', '#457b9d', '#1d3557']
for i, key in enumerate(results.keys()):
    axes[2].bar(x_all + width_all * (i - 1.5), results[key], width_all, label=key, color=colors[i])

axes[2].set_title('3. Overall Final Comparison', fontsize=14, fontweight='bold')
axes[2].set_xticks(x_all)
axes[2].set_xticklabels(metrics_names)
axes[2].legend(loc='lower right')
axes[2].set_ylim(80, 102)

plt.tight_layout()
# 保存为 SVG 格式 (Word 完美原生支持的矢量图)
plt.savefig('./figure/model_comparison.svg', format='svg', bbox_inches='tight')
print(">>> 最终图表已保存为 'model_comparison.svg'")