import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

# 读取数据
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# 目标列
target = "delay_probability"

# 去掉不适合建模的列
exclude_cols = ["timestamp", "risk_classification", "route_risk_level",
                "delay_probability", "delivery_time_deviation"]

# 特征矩阵
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = pd.get_dummies(df[feature_cols])  # one-hot 编码
y = (df[target] > 0.5).astype(int)    # 二分类标签

# 训练随机森林
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)

# 提取特征重要性
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False).head(20)  # 取前20个

# 绘制水平条形图
plt.figure(figsize=(8,6))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Random Forest Feature Importances (Target: delay_probability)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
