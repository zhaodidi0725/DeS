# coding=utf-8
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import shap
import sys
import time

from math import sqrt
from matplotlib import pyplot
import mplcursors
from numpy import concatenate
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.feature_selection import RFECV
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm.notebook import tqdm

# 1. 读取Excel数据
excel_file_path = r"C:\Users\officer\Desktop\补充Al数据.xlsx"  # 指定Excel文件路径
df = pd.read_excel(excel_file_path, sheet_name="交叉验证RFE")
# excel_file_path = r"C:\Users\officer\Desktop\GAN_filled_new.xlsx"  # 指定Excel文件路径
# df = pd.read_excel(excel_file_path, sheet_name="Filled Data")

# 2. 数据预处理
index = df.index
col = df.columns
print(df.head())
df.fillna(0, inplace=True)
# df.dropna(inplace=True)  # 删除包含 NaN 的行
# df = df[~(df[col[57:]] == 0).any(axis=1)] # 删除因变量中含有零值的行
# column_to_normalize = df.columns[2:20]   # 选择要标准化化的列
# scaler = StandardScaler()
# df[column_to_normalize] = scaler.fit_transform(df[column_to_normalize])   # 将选择的列进行标准化处理

# 指定需要处理的列索引
# columns_to_process = ['Cr', 'Ni', 'Cu', 'N', '炉外精炼时长', 'LF终点温度(°C)', '底吹氩量(Nm3)', '送电功率', '电极损耗量']
columns_to_process = ['电极损耗量']
# 循环遍历每个列索引，并对零值进行平均值插值
for column in columns_to_process:
    # 计算当前列的平均值（排除零值）
    mean_value = df[column][df[column] != 0].mean()
    # 将当前列的零值替换为平均值
    df[column] = df[column].replace(0, mean_value)

# 3. 数据划分
X = df.iloc[:, 3:8]  # 特征
y = df.iloc[:, 8]  # 目标标签
feature = X.columns
print(feature)
print(type(y))

# 初始化随机森林回归模型
rf_model = RandomForestRegressor(n_estimators=254, max_depth=16, min_samples_split=2,
                                     min_samples_leaf=1, max_features=0.6573425328054195, random_state=0)
# # 获取模型的所有参数
# params = rf_model.get_params()
# # 打印参数及其值
# for param, value in params.items():
#     print(param, ":", value)

# 使用十折交叉验证评估模型
cv_scores = cross_val_score(rf_model, X, y, cv=10, scoring='r2', n_jobs=-1)
# 输出交叉验证的评估结果
print('Random Forest Cross-Validated R²: %.3f ± %.3f' % (cv_scores.mean(), cv_scores.std()))

# 训练模型（在整个数据集上）
rf_model.fit(X, y)

# 在整个数据集上进行预测（可选）
yhat = rf_model.predict(X)

# 计算评估指标
r2_rf = r2_score(y, yhat)
mae_rf = mean_absolute_error(y, yhat)
rmse_rf = sqrt(mean_squared_error(y, yhat))

# 输出评估结果
print('Random Forest Test r2: %.3f' % r2_rf)
print('Random Forest Test MAE: %.3f' % mae_rf)
print('Random Forest Test RMSE: %.3f' % rmse_rf)

# 输出评估结果
print('Random Forest Test r2: %.3f' % r2_rf)
print('Random Forest Test MAE: %.3f' % mae_rf)
print('Random Forest Test RMSE: %.3f' % rmse_rf)

# 绘制散点图（可选，若需要展示训练结果）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.figure(figsize=(8, 6))
# 绘制实际值与预测值的散点图
plt.scatter(y, yhat, color='blue', label='Actual vs. Predicted', alpha=0.6)

# 绘制对角线
plt.plot([min(y.min(), yhat.min()), max(y.max(), yhat.max())],
         [min(y.min(), yhat.min()), max(y.max(), yhat.max())],
         color='red', linestyle='--')

# 添加标签和标题
plt.title('Actual vs. Predicted')
plt.xlabel('Actual Value')
plt.ylabel('Predicted Value')
plt.legend()

# 显示图形
plt.show()

# # 贝叶斯优化
# from skopt import BayesSearchCV
# from skopt.space import Real, Integer
# # 定义随机森林模型的参数空间
# param_space = {
#     'n_estimators': Integer(10, 500),
#     'max_depth': Integer(1, 100),
#     'min_samples_split': Integer(2, 20),
#     'min_samples_leaf': Integer(1, 10),
#     'max_features': Real(0.1, 1.0),
# }
# # 定义目标函数
# def rf_objective(n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features):
#     rf_model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split,
#                                      min_samples_leaf=min_samples_leaf, max_features=max_features, random_state=42)
#     rf_model.fit(X, y)
#     yhat = rf_model.predict(X)
#     return -r2_score(y, yhat)  # 返回负的R^2分数，因为BayesianOptimization寻找最小值
# # 使用BayesianOptimization进行优化
# opt = BayesSearchCV(RandomForestRegressor(random_state=42), param_space, n_iter=100, cv=5)
# opt.fit(X, y)
# # 输出最佳参数
# print("Best parameters found: ", opt.best_params_)
#
# # 创建热图显示输入各特征之间的关系
# plt.figure(figsize=(20, 20), dpi=50)
# sns.heatmap(np.corrcoef(X, rowvar=False),
#             annot=True,
#             cmap='coolwarm',
#             fmt=".2f",
#             xticklabels=X.columns, yticklabels=X.columns,
#             )
# plt.xlabel(' ')
# plt.ylabel(' ')
# plt.title('自变量相关性')
# plt.show()

# 6.可视化特征重要性
feature_importance = rf_model.estimators_[0].feature_importances_  # 这里选择第一个输出的模型获取特征重要性
print("特征重要性:", feature_importance)
sorted_idx = np.argsort(feature_importance)[::-1]
# 绘制特征排序
plt.bar(range(len(feature_importance)), feature_importance[sorted_idx])
for i, v in enumerate(feature_importance[sorted_idx]):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=7)
plt.xticks(range(len(feature_importance)), feature[sorted_idx], rotation=90)
plt.xlabel('特征')
plt.ylabel('特征重要性')
plt.title('各因素重要性排序')
plt.show()

# # 使用递归特征删除（RFE）
# mse_list = []
# r2_list = []
# removed_features = []
# feature_names = X.columns
#
# for n_features in range(X.shape[1], 0, -1):
#     rfe = RFE(estimator=rf_model, n_features_to_select=n_features)
#     rfe.fit(X, y)
#
#     # 使用选择的特征训练模型并计算MSE
#     X_rfe = rfe.transform(X)
#     X_rfe = rfe.transform(X)
#     rf_model.fit(X_rfe, y)
#     y_pred = rf_model.predict(X_rfe)
#     mse = mean_squared_error(y, y_pred)
#     r2 = r2_score(y, y_pred)
#
#     # 记录MSE和R2
#     mse_list.append(mse)
#     r2_list.append(r2)
#
#     # 记录删除的特征
#     removed = [feature_names[i] for i in range(len(rfe.support_)) if not rfe.support_[i]]
#     removed_features.append(removed)
#
# # 输出每次删除的特征
# for i in range(len(removed_features)):
#     print(f"Number of features Removed: {i}")
#     print(f"Removed features: {removed_features[i]}")
#     print("MSE:", mse_list[i])
#     print("R2:", r2_list[i])
#     print("---------")
#
# # 绘制误差波动曲线和R2曲线（双 y 轴）
# fig, ax1 = plt.subplots(figsize=(12, 6))
#
# # MSE 曲线
# color = 'tab:blue'
# ax1.set_xlabel('Number of Removed Features')
# ax1.set_ylabel('Mean Squared Error', color=color)
# ax1.plot(range(1, len(removed_features) + 1), mse_list, marker='o', linestyle='-', color=color, label='MSE')
# ax1.tick_params(axis='y', labelcolor=color)
#
# # R2 曲线
# ax2 = ax1.twinx()
# color = 'tab:red'
# ax2.set_ylabel('R&^2&', color=color)
# ax2.plot(range(1, len(removed_features) + 1), r2_list, marker='o', linestyle='-', color=color, label='R²')
# ax2.tick_params(axis='y', labelcolor=color)
#
# # 标题和网格
# plt.title('MSE and R² vs. Number of Removed Features after Recursive Feature Elimination')
# fig.tight_layout()
# plt.grid(True)
# plt.show()

# 定义误差范围
error_range = 0.002
# 重置索引，确保索引从 0 开始递增
y = y.reset_index(drop=True)
# 计算误差区间的上下边界
lower_bound = y - error_range
upper_bound = y + error_range
# 计算落在预测区间内的点的索引
within_range_indices = []
for j in range(len(y)):
    if lower_bound[j] <= yhat[j] <= upper_bound[j]:
        within_range_indices.append(j)
# 计算命中率
hit_rate = len(within_range_indices) / len(y) * 100
# 绘制预测值-实际值散点图
plt.figure(figsize=(8, 6))
scatter = plt.scatter(y, yhat, color='blue', label='Predicted vs Actual')
# 绘制45度线
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='black', linestyle='--', label='Ideal Prediction')
# 绘制误差区间的平行虚线
plt.plot([y.min(), y.max()], [y.min() - error_range, y.max() - error_range], color='red', linestyle='--', alpha=0.5)
plt.plot([y.min(), y.max()], [y.min() + error_range, y.max() + error_range], color='red', linestyle='--', alpha=0.5)
# 标识落在预测区间内的点
plt.scatter(y[within_range_indices], yhat[within_range_indices], color='green', label='Within Prediction Interval')
# 添加文本标签显示落在预测区间内的样本数量和命中率
plt.text(0.05, 0.95, f'Samples within Prediction Interval: {len(within_range_indices)}', transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')
plt.text(0.05, 0.90, f'Hit Rate: {hit_rate:.2f}%', transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')
# 设置 X 轴和 Y 轴的范围
plt.xlim(y.min(), y.max())
plt.ylim(y.min(), y.max())
plt.xlabel('Actual Value')
plt.ylabel('Predicted Value')
plt.title('Predicted vs Actual Values with Error Intervals and Within Prediction Interval')
plt.legend(loc='lower right')
# 使用mplcursors插件来在鼠标悬停时显示值
mplcursors.cursor(scatter).connect(
    "add", lambda sel: sel.annotation.set_text(
        f'({sel.target[0]:.8f}, {sel.target[1]:.8f})'
    )
)
# 显示图形
plt.grid(True)
plt.show()

# # 使用 TreeExplainer 对模型进行解释
# explainer = shap.TreeExplainer(rf_model)
# # 计算 SHAP 值
# shap_values = explainer.shap_values(X)
# # 绘制汇总图
# shap.summary_plot(shap_values, X, feature_names=feature)
# # 取每个特征的SHAP值的绝对值的平均值作为该特征的重要性
# shap.summary_plot(shap_values, X, plot_type="bar")