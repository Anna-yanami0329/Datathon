import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# Reclassify risk levels based on threshold values
def classify_risk(p):
    if p < 0.10:
        return "Low"
    elif p <= 0.50:
        return "Moderate"
    else:
        return "High"

df["risk_classification"] = df["delay_probability"].apply(classify_risk)

# Plot count distribution of risk classifications
plt.figure(figsize=(6,4))
sns.countplot(
    x="risk_classification",
    hue="risk_classification",
    data=df,
    order=["High", "Moderate", "Low"],
    palette="Set2",
    legend=False
)
plt.title("Counts: Risk Classification")
plt.xlabel("Risk Classification")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

