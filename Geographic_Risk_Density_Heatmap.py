import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# 确认分类值
print(df["risk_classification"].unique())

# 筛选高风险数据（注意这里改成 High Risk）
high_risk = df[df["risk_classification"] == "High Risk"].dropna(
    subset=["vehicle_gps_longitude","vehicle_gps_latitude"]
)

plt.figure(figsize=(8,6))
sns.kdeplot(
    x=high_risk["vehicle_gps_longitude"],
    y=high_risk["vehicle_gps_latitude"],
    cmap="Reds",
    fill=True,
    thresh=0.05,
    alpha=0.7
)
plt.title("Geographic Risk Density Heatmap")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.show()

