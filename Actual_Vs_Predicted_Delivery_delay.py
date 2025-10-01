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

# Select features (exclude target and irrelevant columns)
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = pd.get_dummies(df[feature_cols])  # one-hot encoding for categorical variables
y = df[target]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train Random Forest Regressor
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# Make predictions
y_pred = rf.predict(X_test)

# Plot Actual vs Predicted scatter plot
plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.5, color="blue")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', lw=2)  # Ideal line y = x
plt.title("Actual vs Predicted Delivery Delay")
plt.xlabel("Actual Delivery Delay")
plt.ylabel("Predicted Delivery Delay")
plt.tight_layout()
plt.show()
