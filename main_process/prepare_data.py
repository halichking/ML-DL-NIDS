import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# ================= 1. 配置路径与参数 =================
DATA_PATH = '../archive/Train_data.csv'
SAVE_DIR = './data/'
SEQ_LENGTH = 10
TEST_SIZE = 0.2
RANDOM_STATE = 42

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# ================= 2. 读取与预处理 (与原代码保持一致) =================
print("正在加载并预处理数据...")
df = pd.read_csv(DATA_PATH)

categorical_cols = ['protocol_type', 'service', 'flag']
df = pd.get_dummies(df, columns=categorical_cols, dtype=float)
df['class'] = df['class'].apply(lambda x: 0 if x == 'normal' else 1)

feature_names = df.drop('class', axis=1).columns.tolist()
X_raw = df.drop('class', axis=1).values
y_raw = df['class'].values

# 特征归一化
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_raw)

# ================= 3. 构建深度学习(3D)序列与机器学习(2D)对齐特征 =================
print("正在对齐时序序列(DL)与单包特征(ML)...")
X_seq, y_seq, X_2d_aligned = [], [], []

# 核心逻辑：为了保证 ML 和 DL 预测的是完全一样的目标(y)
# DL 使用 [i : i+10] 的数据预测第 i+9 个包
# ML 直接使用第 i+9 个包的数据预测第 i+9 个包
for i in range(len(X_scaled) - SEQ_LENGTH):
    X_seq.append(X_scaled[i : i + SEQ_LENGTH])
    y_seq.append(y_raw[i + SEQ_LENGTH - 1])
    X_2d_aligned.append(X_scaled[i + SEQ_LENGTH - 1])

X_seq = np.array(X_seq)
X_2d_aligned = np.array(X_2d_aligned)
y_seq = np.array(y_seq)

# ================= 4. 统一划分数据集 =================
print("正在统一划分训练集和测试集...")
# 一次性将 3D序列、2D特征 和 标签 一起划分，确保它们的索引被完全同步打乱！
X_train_3d, X_test_3d, X_train_2d, X_test_2d, y_train, y_test = train_test_split(
    X_seq, X_2d_aligned, y_seq,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_seq
)

# ================= 5. 保存处理好的数据 =================
print(f"训练集大小: {len(y_train)}, 测试集大小: {len(y_test)}")
print(f"机器学习特征维度: {X_train_2d.shape}, 深度学习特征维度: {X_train_3d.shape}")

# 将所有数据打包存入一个 .npz 文件
np.savez_compressed(
    os.path.join(SAVE_DIR, 'processed_data.npz'),
    X_train_3d=X_train_3d, X_test_3d=X_test_3d,
    X_train_2d=X_train_2d, X_test_2d=X_test_2d,
    y_train=y_train, y_test=y_test
)

# 保存特征名称，供随机森林和逻辑回归画特征重要性图使用
joblib.dump(feature_names, os.path.join(SAVE_DIR, 'feature_names.pkl'))
print(f"数据划分完成！已保存至 {SAVE_DIR} 目录下。")