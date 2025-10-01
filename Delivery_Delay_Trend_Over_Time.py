import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# Ensure the timestamp column is in datetime format
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Aggregate by month and calculate the average delivery delay
delay_trend = df.resample("M", on="timestamp")["delivery_time_deviation"].mean()

# Plot the time series trend
plt.figure(figsize=(12,6))
plt.plot(delay_trend.index, delay_trend.values, marker="o", linestyle="-", color="steelblue", alpha=0.7)
plt.title("Delivery Delay Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Average Delivery Time Deviation (days)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()



