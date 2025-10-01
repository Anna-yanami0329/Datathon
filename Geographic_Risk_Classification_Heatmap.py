import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# Plot scatter map by risk classification
plt.figure(figsize=(8,6))
sns.scatterplot(
    x="vehicle_gps_longitude",
    y="vehicle_gps_latitude",
    hue="risk_classification",
    data=df,
    palette={"High Risk": "red", "Moderate Risk": "orange", "Low Risk": "green"},
    alpha=0.6,
    s=30
)

plt.title("Geographic Risk Classification Heatmap")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.legend(title="Risk Level")
plt.tight_layout()
plt.show()
