import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# Target column
target = "delay_probability"

# Drop columns not suitable for modeling
exclude_cols = ["timestamp", "risk_classification", "route_risk_level",
                "delay_probability", "delivery_time_deviation"]

# Feature matrix
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = pd.get_dummies(df[feature_cols])  # one-hot encoding for categorical variables
y = (df[target] > 0.5).astype(int)    # binary classification label

# Train Random Forest classifier
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)

# Extract feature importances
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False).head(20)  # top 20 features

# Plot horizontal bar chart
plt.figure(figsize=(8,6))
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Random Forest Feature Importances (Target: delay_probability)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

