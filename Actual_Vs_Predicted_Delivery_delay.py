import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# 读取数据
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# 目标列：交付时间偏差（delivery_time_deviation）
target = "delivery_time_deviation"

# 去掉不适合建模的列
exclude_cols = ["timestamp", "risk_classification", "route_risk_level",
                "delay_probability", "delivery_time_deviation"]

feature_cols = [col for col in df.columns if col not in exclude_cols]
X = pd.get_dummies(df[feature_cols])  # one-hot 编码
y = df[target]

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 训练随机森林回归模型
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# 预测
y_pred = rf.predict(X_test)

# 绘制实际 vs 预测散点图
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.5, color="blue")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', lw=2)  # 理想线 y=x
plt.title("Actual vs Predicted Delivery Delay")
plt.xlabel("Actual Delivery Delay")
plt.ylabel("Predicted Delivery Delay")
plt.tight_layout()
plt.show()
