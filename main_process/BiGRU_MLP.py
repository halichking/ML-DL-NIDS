import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import random
import os

# ================= 0. 锁定全局随机种子 (保证结果绝对可复现) =================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # 如果你有多个 GPU
    # 强制 cuDNN 使用确定性算法
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 调用函数，锁死种子为 42
seed_everything(42)
print("全局随机种子已锁定为 42！")
# =========================================================================

# # ================= 1. 读取数据 =================
# # 确保 Train_data.csv 和这个代码文件在同一个文件夹下
# df = pd.read_csv('../archive/Train_data.csv')
#
# # ================= 2. 数据预处理 (独热编码升级版) =================
# # 【核心修改 1】：放弃 LabelEncoder，改用 pandas 的 get_dummies 进行独热编码
# # 这样 tcp, udp 等类别会展开成多列 (0和1)，彻底消除神经网络对数字大小的误解
# categorical_cols = ['protocol_type', 'service', 'flag']
# df = pd.get_dummies(df, columns=categorical_cols, dtype=float)
#
# # 将标签转换为0和1
# # 更鲁棒的二分类处理：只要不是 normal，就统统标记为 anomaly (1)
# df['class'] = df['class'].apply(lambda x: 0 if x == 'normal' else 1)
#
# # 提取特征矩阵 X 和标签 y
# X_raw = df.drop('class', axis=1).values
# y_raw = df['class'].values
#
# # 特征归一化（极其重要！网络流量数字差异极大，不归一化 GRU 无法收敛）
# scaler = MinMaxScaler()
# X_scaled = scaler.fit_transform(X_raw)
#
#
# # ================= 3. 构建滑动窗口序列 =================
# def create_sequences(features, labels, seq_length):
#     X_seq = []
#     y_seq = []
#     for i in range(len(features) - seq_length):
#         X_seq.append(features[i:i + seq_length])
#         # 用窗口内最后一个数据包的标签，作为这段序列的定性标签
#         y_seq.append(labels[i + seq_length - 1])
#     return np.array(X_seq), np.array(y_seq)
#
#
# SEQ_LENGTH = 10  # 窗口大小设为 10
# X_seq, y_seq = create_sequences(X_scaled, y_raw, SEQ_LENGTH)
#
# # 划分训练集和测试集 (80% 训练，20% 测试)
# X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42, stratify=y_seq)
#
# # 转换为 PyTorch 认识的张量 (Tensor)
# X_train_tensor = torch.FloatTensor(X_train)
# y_train_tensor = torch.LongTensor(y_train)
# X_test_tensor = torch.FloatTensor(X_test)
# y_test_tensor = torch.LongTensor(y_test)
#
# train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=64, shuffle=True)
# test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=64, shuffle=False)
# INPUT_DIM = X_scaled.shape[1]
############################# 修改 #######################################
# ================= 1. 直接读取统一划分好的数据 =================
print("正在加载预处理好的 3D 时序数据...")
data = np.load('./data/processed_data.npz')
X_train = data['X_train_3d']
X_test = data['X_test_3d']
y_train = data['y_train']
y_test = data['y_test']

# 转换为 PyTorch 认识的张量 (Tensor)
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.LongTensor(y_train)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.LongTensor(y_test)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=64, shuffle=False)

# 获取输入维度喂给网络 (3D张量的最后一维即为特征数)
INPUT_DIM = X_train.shape[2]
############################# 修改 #######################################

# ================= 4. 定义 GRU 模型 =================
# ================= 4. 定义 GRU 模型 (升级版：加入 MLP 分类头) =================
class BiGRU_NIDS_Advanced(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout_rate=0.2):
        super(BiGRU_NIDS_Advanced, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 优化 1：在多层 GRU 之间直接加入隐性 Dropout，防止时序特征过拟合
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers,
                          batch_first=True, bidirectional=True, dropout=0.2)

        # 优化 2：构建强力的 MLP (多层感知机) 分类头
        # 加入了 Linear, BatchNorm, ReLU 和 Dropout 的黄金组合
        self.classifier = nn.Sequential(
            # 第一层全连接：接收 BiGRU 的双向特征 (hidden_dim * 2)
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),  # 批量归一化：稳定数据分布，加速收敛
            nn.ReLU(),  # 激活函数：加入非线性表达能力
            nn.Dropout(dropout_rate),  # 随机失活：随机掐断神经元，极其有效地防止过拟合

            # 第二层全连接：进一步压缩特征维度
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            # 最后一层：输出最终的 2 分类结果
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(x.device)
        out, h_n = self.gru(x, h0)

        forward_last = h_n[-2, :, :]
        backward_last = h_n[-1, :, :]
        final_feature = torch.cat((forward_last, backward_last), dim=1)

        # 优化 3：不再直接输出，而是送入我们精心设计的 MLP 分类头
        out = self.classifier(final_feature)
        return out


# 【核心修改 2】：此时的 INPUT_DIM 不再是 41 了！
# 经过独热编码，原本的 3 列字符串会展开成几十上百列（通常总维度会变成 120 维左右）
# 这行代码会自动获取展开后的新维度，喂给网络
# INPUT_DIM = X_scaled.shape[1]
HIDDEN_DIM = 64  # 隐藏层神经元个数
NUM_LAYERS = 2  # 两层 GRU
OUTPUT_DIM = 2  # 二分类 (正常/异常)

# 实例化时使用新的高级模型
# 注意这里其他参数不变，直接改类名即可
model = BiGRU_NIDS_Advanced(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS, OUTPUT_DIM)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# ================= 5. 定义损失函数和优化器 =================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ================= 6. 训练循环 =================
EPOCHS = 20
train_losses = []

# 这里加了个打印，你可以直观看到独热编码后特征维度暴涨了多少
print(f"开始训练 BiGRU 网络... 当前输入特征维度已扩展为: {INPUT_DIM} 维")
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {avg_loss:.4f}")

# ================= 7. 测试和评估 =================
model.eval()
all_preds = []
all_targets = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X = batch_X.to(device)
        outputs = model(batch_X)
        _, preds = torch.max(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(batch_y.numpy())

accuracy = accuracy_score(all_targets, all_preds)
print(f"\n测试集准确率: {accuracy * 100:.2f}%")

# ================= 8. 绘制结果图表并保存 =================
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, EPOCHS + 1), train_losses, marker='o', color='b')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(range(1, EPOCHS + 1))
plt.grid(True)
# ====== 新增：在第一张图上标注准确率 ======
# transform=plt.gca().transAxes 意味着 x 和 y 的坐标是在 0.0 到 1.0 的相对比例
# 0.5, 0.8 大概是在图表的正中偏上方
plt.text(0.5, 0.8, f'Test Accuracy: {accuracy * 100:.2f}%',
         transform=plt.gca().transAxes,
         fontsize=12,
         color='darkred',
         fontweight='bold',
         ha='center', # 水平居中
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.5'))
# ==========================================

plt.subplot(1, 2, 2)
cm = confusion_matrix(all_targets, all_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Anomaly'], yticklabels=['Normal', 'Anomaly'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.tight_layout()
# plt.savefig('./figure/BiGRU_MLP.png')
plt.savefig('./figure/BiGRU_MLP.svg', format='svg', bbox_inches='tight')

print("结果图已保存为 BiGRU_MLP.svg (可直接用于报告！)")

# BiGRU-MLP 脚本里加这句：
torch.save(model.state_dict(), './model/bigru_mlp.pth')
print("深度学习模型权重已保存为 pth 文件！")