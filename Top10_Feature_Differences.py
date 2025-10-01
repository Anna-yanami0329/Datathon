import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# Keep only high-risk and low-risk records
subset = df[df["risk_classification"].isin(["High Risk", "Low Risk"])]

# Calculate mean difference for each feature between high-risk and low-risk groups
exclude_cols = ["timestamp", "risk_classification", "route_risk_level",
                "delay_probability", "delivery_time_deviation"]

feature_cols = [col for col in df.columns if col not in exclude_cols]

diffs = {}
for col in feature_cols:
    try:
        high_mean = subset[subset["risk_classification"] == "High Risk"][col].mean()
        low_mean  = subset[subset["risk_classification"] == "Low Risk"][col].mean()
        diffs[col] = high_mean - low_mean
    except:
        continue

# Convert to DataFrame and select top 10 features with the largest differences
diffs_df = pd.DataFrame.from_dict(diffs, orient="index", columns=["Difference"])
diffs_df = diffs_df.reindex(diffs_df["Difference"].abs().sort_values(ascending=False).index)
top10 = diffs_df.head(10)

# Plot horizontal bar chart
plt.figure(figsize=(8,6))
sns.barplot(x=top10["Difference"], y=top10.index, palette="coolwarm")
plt.axvline(0, color="black", linestyle="--")
plt.title("Top 10 Feature Differences (High Risk vs Low Risk)")
plt.xlabel("Mean Difference (High - Low)")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

