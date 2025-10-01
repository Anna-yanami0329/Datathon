import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# 读取数据
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# 目标列：交付时间偏差
target = "delivery_time_deviation"

# 去掉不适合建模的列
exclude_cols = ["timestamp", "risk_classification", "route_risk_level",
                "delay_probability", "delivery_time_deviation"]

feature_cols = [col for col in df.columns if col not in exclude_cols]
X = pd.get_dummies(df[feature_cols])
y = df[target]

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 训练模型
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# 预测
y_pred = rf.predict(X_test)

# 计算残差
residuals = y_test - y_pred

# 绘制残差分布图
plt.figure(figsize=(8,5))
sns.histplot(residuals, kde=True, color="skyblue", edgecolor="blue", bins=30)
plt.axvline(0, color="red", linestyle="--", label="Zero Error")
plt.title("Residual Distribution of Delivery Delay Prediction")
plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.show()
