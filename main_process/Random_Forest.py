import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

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

# ======= 下面直接进入原来的 "3. 训练并保存" 环节 =======
# print(f"开始训练随机森林 (特征维度: {x_train.shape[1]})...")

# ==========================================
# 3. 训练并保存随机森林
# ==========================================
print(f"开始训练随机森林 (特征维度: {x_train.shape[1]})...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(x_train, y_train)

# 保存模型供后续大比武使用
joblib.dump(rf_model, './model/rf_model.pkl')
print("模型已保存为 rf_model.pkl")

y_pred = rf_model.predict(x_test)
rf_score = accuracy_score(y_test, y_pred)
print(f"随机森林 (Random Forest) 测试集准确率: {rf_score * 100:.2f}%\n")

# ==========================================
# 6. 核心图表绘制 (混淆矩阵 & 特征重要性)
# ==========================================
print("正在生成分析图表...")
plt.figure(figsize=(14, 6))

# --- 图 1：混淆矩阵 (Confusion Matrix) ---
plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal (0)', 'Anomaly (1)'],
            yticklabels=['Normal (0)', 'Anomaly (1)'])
plt.title('Random Forest: Confusion Matrix', fontsize=14)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

# --- 图 2：特征重要性 (Top 10 Feature Importances) ---
plt.subplot(1, 2, 2)
# 获取重要性得分并与特征名绑定
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1][:10]  # 只取排名前 10 的特征
top_features = [feature_names[i] for i in indices]
top_importances = importances[indices]

sns.barplot(x=top_importances, y=top_features, palette='viridis')
plt.title('Top 10 Feature Importances in Attack Detection', fontsize=14)
plt.xlabel('Relative Importance', fontsize=12)
plt.ylabel('Network Features', fontsize=12)

# 2. ====== 核心修改：在整个大图的正中间偏下标注准确率 ======
# x=0.5 表示整个图片的水平正中心，y=0.12 表示距离底部 12% 的高度 (偏下)
plt.figtext(0.45, 0.05, f'Test Accuracy: {rf_score * 100:.2f}%',
            ha='center', va='center', # 水平和垂直都居中对齐
            fontsize=14,              # 字号稍微调大一点，显得更有分量
            color='darkred',
            fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=0.6', zorder=10))
# ==========================================

plt.tight_layout()
# plt.savefig('./figure/Random_Forest.png', dpi=300)
# 保存为 SVG 格式 (Word 完美原生支持的矢量图)
plt.savefig('./figure/Random_Forest.svg', format='svg', bbox_inches='tight')
print("图表已成功保存为 'Random_Forest.svg'！")

# # 训练完之后保存
# # joblib.dump(lr_model, 'lr_model.pkl')
# joblib.dump(rf_model, './model/rf_model.pkl')
# print("机器学习模型已保存为 pkl 文件！")