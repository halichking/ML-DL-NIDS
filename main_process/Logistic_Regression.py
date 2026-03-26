import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# 强制嵌入 TrueType 字体，满足学术出版的标准要求
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
# 统一设置无衬线字体，在 Word 中显示更清晰
mpl.rcParams['font.family'] = 'sans-serif'

# # ==========================================
# # 1. 加载数据与预处理 (统一使用 One-Hot)
# # ==========================================
# print("正在加载数据...")
# dataset = pd.read_csv("../archive/Train_data.csv")
#
# # 关键改动：使用 get_dummies 确保维度与深度学习一致 (118维)
# categorical_cols = ['protocol_type', 'service', 'flag']
# dataset = pd.get_dummies(dataset, columns=categorical_cols, dtype=float)
#
# dataset['class'] = dataset['class'].map({'normal': 0, 'anomaly': 1})
# feature_names = dataset.drop(columns='class').columns.tolist()
#
# # ==========================================
# # 2. 划分数据集与归一化
# # ==========================================
# X = dataset.drop(columns='class')
# y = dataset['class']
#
# # 保持 random_state=42 以确保测试集对齐
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#
# scaler = MinMaxScaler()
# x_train = scaler.fit_transform(X_train)
# x_test = scaler.transform(X_test)
# ================= 1. 直接读取统一划分好的数据 =================
print("正在加载预处理好的 2D 数据...")
data = np.load('./data/processed_data.npz')
x_train = data['X_train_2d']
x_test = data['X_test_2d']
y_train = data['y_train']
y_test = data['y_test']

feature_names = joblib.load('./data/feature_names.pkl')

# ==========================================
# 3. 训练并保存逻辑回归
# ==========================================
print(f"开始训练逻辑回归 (特征维度: {x_train.shape[1]})...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(x_train, y_train)

# 保存模型供后续大比武使用
joblib.dump(lr_model, './model/lr_model.pkl')
print("模型已保存为 lr_model.pkl")

y_pred = lr_model.predict(x_test)
print(f"准确率: {accuracy_score(y_test, y_pred) * 100:.2f}%")


lr_score = accuracy_score(y_test, y_pred)
print(f"逻辑回归 (Logistic Regression) 测试集准确率: {lr_score * 100:.2f}%\n")

# ==========================================
# 4. 绘图：混淆矩阵与特征权重
# ==========================================
print("正在生成分析图表...")
plt.figure(figsize=(14, 6))

# --- 图 1：混淆矩阵 ---
# 换成橙色系 (Oranges) 方便和随机森林的蓝色系 (Blues) 做区分
plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
            xticklabels=['Normal (0)', 'Anomaly (1)'],
            yticklabels=['Normal (0)', 'Anomaly (1)'])
plt.title('Logistic Regression: Confusion Matrix', fontsize=14)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

# --- 图 2：特征权重 (绝对值 Top 10) ---
plt.subplot(1, 2, 2)
# 逻辑回归的系数 (coef_) 绝对值越大，说明对分类的贡献越强
importances = np.abs(lr_model.coef_[0])
indices = np.argsort(importances)[::-1][:10]
top_features = [feature_names[i] for i in indices]
top_importances = importances[indices]

# 使用 magma 配色
sns.barplot(x=top_importances, y=top_features, palette='magma')
plt.title('Top 10 Feature Weights (Absolute Magnitude)', fontsize=14)
plt.xlabel('Weight Magnitude', fontsize=12)
plt.ylabel('Network Features', fontsize=12)

# 2. ====== 核心修改：在整个大图的正中间偏下标注准确率 ======
# x=0.5 表示整个图片的水平正中心，y=0.12 表示距离底部 12% 的高度 (偏下)
plt.figtext(0.45, 0.05, f'Test Accuracy: {lr_score * 100:.2f}%',
            ha='center', va='center', # 水平和垂直都居中对齐
            fontsize=14,              # 字号稍微调大一点，显得更有分量
            color='darkred',
            fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=0.6', zorder=10))
# ==========================================

plt.tight_layout()
# plt.savefig('./figure/Logistic_Regression.png', dpi=300)

# 保存为 SVG 格式 (Word 完美原生支持的矢量图)
plt.savefig('./figure/Logistic_Regression.svg', format='svg', bbox_inches='tight')

print("图表已成功保存为 'Logistic_Regression.svg'！")

# # 训练完之后保存
# joblib.dump(lr_model, './model/lr_model.pkl')
# # joblib.dump(rf_model, 'rf_model.pkl')
# print("机器学习模型已保存为 pkl 文件！")