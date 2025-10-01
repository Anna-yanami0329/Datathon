import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# Target column: delivery time deviation
target = "delivery_time_deviation"

# Drop columns not suitable for modeling
exclude_cols = ["timestamp", "risk_classification", "route_risk_level",
                "delay_probability", "delivery_time_deviation"]

# Feature matrix
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = pd.get_dummies(df[feature_cols])
y = df[target]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train Random Forest model
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# Make predictions
y_pred = rf.predict(X_test)

# Calculate residuals
residuals = y_test - y_pred

# Plot residual distribution
plt.figure(figsize=(8,5))
sns.histplot(residuals, kde=True, color="skyblue", edgecolor="blue", bins=30)
plt.axvline(0, color="red", linestyle="--", label="Zero Error")
plt.title("Residual Distribution of Delivery Delay Prediction")
plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.show()

