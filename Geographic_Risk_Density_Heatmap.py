import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# Check unique values in the risk classification column
print(df["risk_classification"].unique())

# Filter high-risk data (note: make sure the label matches exactly "High Risk")
high_risk = df[df["risk_classification"] == "High Risk"].dropna(
    subset=["vehicle_gps_longitude", "vehicle_gps_latitude"]
)

# Plot geographic density heatmap for high-risk points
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


