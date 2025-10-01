import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv("dynamic_supply_chain_logistics_dataset.csv")

# 确保时间列是 datetime 格式
df["timestamp"] = pd.to_datetime(df["timestamp"])

# 按月聚合，计算平均交付延迟
delay_trend = df.resample("M", on="timestamp")["delivery_time_deviation"].mean()

# 绘制时间序列图
plt.figure(figsize=(12,6))
plt.plot(delay_trend.index, delay_trend.values, marker="o", linestyle="-", color="steelblue", alpha=0.7)
plt.title("Delivery Delay Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Average Delivery Time Deviation (days)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


