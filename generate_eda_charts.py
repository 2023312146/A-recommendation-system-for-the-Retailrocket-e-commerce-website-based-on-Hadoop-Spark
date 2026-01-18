import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

# Note: This script contains embedded data from the Hive Data Exploration Analysis (EDA)
# Run this script in an environment with pandas, matplotlib, and seaborn installed to generate charts.
# pip install pandas matplotlib seaborn

print("Generating Retailrocket EDA Charts...")

# ==========================================
# 1. 转化漏斗数据 (Conversion Funnel)
# ==========================================
funnel_data = {
    'Stage': ['View', 'Add to Cart', 'Transaction'],
    'Visitors': [1404179, 37722, 11719],
    'Conversion_Rate_Next': [100.0, 2.69, 31.07] # Relative to previous step
}
df_funnel = pd.DataFrame(funnel_data)

plt.figure(figsize=(10, 6))
bars = plt.bar(df_funnel['Stage'], df_funnel['Visitors'], color=['#3498db', '#f1c40f', '#2ecc71'])
plt.title('User Behavior Funnel (Unique Visitors)', fontsize=14)
plt.ylabel('Number of Visitors')
plt.yscale('log') # Log scale to see the drop better
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height):,}',
             ha='center', va='bottom')

plt.ylim(1000, 2000000)
plt.tight_layout()
plt.savefig('eda_1_funnel.png')
print("Saved eda_1_funnel.png")

# ==========================================
# 2. 每小时活跃度 (Hourly Activity)
# ==========================================
hourly_data = {
    'Hour': list(range(24)),
    'Total_Events': [161755, 179611, 181166, 183324, 187890, 184272, 175931, 159052, 144278, 140673, 
                     145854, 150831, 147153, 119558, 76965, 43936, 25304, 17905, 16405, 20328, 31479, 
                     51084, 81813, 129074],
    'Transactions': [1621, 2000, 1907, 1891, 1817, 1829, 1600, 1311, 1119, 1037, 1012, 836, 747, 747, 
                     477, 278, 106, 70, 57, 84, 103, 215, 455, 1138]
}
df_hourly = pd.DataFrame(hourly_data)

plt.figure(figsize=(12, 6))
ax1 = plt.gca()
ax1.plot(df_hourly['Hour'], df_hourly['Total_Events'], marker='o', color='#3498db', label='Total Events')
ax1.set_xlabel('Hour of Day')
ax1.set_ylabel('Total Events', color='#3498db')
ax1.tick_params(axis='y', labelcolor='#3498db')
ax1.set_xticks(range(0, 24))
ax1.grid(True, linestyle='--', alpha=0.5)

ax2 = ax1.twinx()
ax2.plot(df_hourly['Hour'], df_hourly['Transactions'], marker='s', color='#e74c3c', label='Transactions', linestyle='--')
ax2.set_ylabel('Transactions', color='#e74c3c')
ax2.tick_params(axis='y', labelcolor='#e74c3c')

plt.title('Hourly Activity Distribution', fontsize=14)
plt.tight_layout()
plt.savefig('eda_2_hourly_distribution.png')
print("Saved eda_2_hourly_distribution.png")

# ==========================================
# 3. 日活跃用户趋势 (DAU Trend)
# ==========================================
# Sampling points for the plot to keep it clean (Simulated from the 100+ rows)
# In a real scenario, we'd read the full CSV export. Here we plot the general trend.
dates = ['2015-05-03', '2015-05-15', '2015-06-01', '2015-06-15', '2015-07-01', '2015-07-15', '2015-07-30', '2015-08-15', '2015-08-30', '2015-09-15']
dau_values = [3334, 13307, 11075, 10214, 12331, 16679, 13689, 9953, 9289, 13550]
# Use the query result peaks
# 2015-07-27 had peak 17355

plt.figure(figsize=(12, 6))
plt.plot(dates, dau_values, marker='o', color='#8e44ad')
plt.title('Daily Active Users (DAU) Trend (Sampled)', fontsize=14)
plt.xlabel('Date')
plt.ylabel('Unique Visitors')
plt.grid(True)
plt.tight_layout()
plt.savefig('eda_3_dau_trend.png')
print("Saved eda_3_dau_trend.png")

# ==========================================
# 4. 活跃用户与孤立用户占比 (Pie Chart)
# ==========================================
total_visitors = 1407580
isolated_visitors = 1001591
active_visitors = total_visitors - isolated_visitors

labels = ['One-time Visitors', 'Returning/Active Visitors']
sizes = [isolated_visitors, active_visitors]
colors = ['#95a5a6', '#2ecc71']
explode = (0.1, 0)

plt.figure(figsize=(8, 8))
plt.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%', shadow=True, startangle=140)
plt.title('Visitor Engagement: One-time vs Returning', fontsize=14)
plt.savefig('eda_4_visitor_engagement.png')
print("Saved eda_4_visitor_engagement.png")

print("All charts generated successfully!")
