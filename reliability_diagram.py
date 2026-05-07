import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)

sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

n = 20000

categories = ['颜色', '材质', '风格', '季节', 'IP联名', '联名款', '限定']
weights = [0.38, 0.25, 0.20, 0.10, 0.05, 0.015, 0.005]

df = pd.DataFrame()
df['category'] = np.random.choice(categories, size=n, p=weights)

llm_raw = np.random.beta(5, 2, size=n)
df['llm_raw_confidence'] = 0.6 + llm_raw * (0.99 - 0.6)

shift = 0.08 + (df['llm_raw_confidence'] - 0.6) * 0.1
base_rate = df['llm_raw_confidence'] - shift

category_correction = {
    '颜色': 0.12,
    'IP联名': -0.15,
    '联名款': -0.15,
    '限定': -0.15,
    '风格': -0.05,
    '材质': 0.08,
    '季节': 0.09,
}
for cat, corr in category_correction.items():
    mask = df['category'] == cat
    base_rate.loc[mask] += corr

base_rate = base_rate.clip(0.02, 0.98)

noise = np.random.normal(0, 0.03, size=n)
final_prob = (base_rate + noise).clip(0.02, 0.98)

df['true_rate'] = base_rate
df['final_prob'] = final_prob
df['ground_truth'] = np.random.binomial(1, final_prob)

def compute_bin_metrics(subset):
    df_binned = subset.copy()
    df_binned['bin'] = pd.qcut(df_binned['llm_raw_confidence'], q=10, labels=False)
    summary = df_binned.groupby('bin').agg(
        bin_mean_conf=('llm_raw_confidence', 'mean'),
        bin_actual_acc=('ground_truth', 'mean'),
        bin_count=('ground_truth', 'size'),
    ).sort_index().reset_index()
    return summary

overall = compute_bin_metrics(df)

color_mask = df['category'] == '颜色'
color_data = compute_bin_metrics(df[color_mask])

ip_categories = ['IP联名', '联名款', '限定']
ip_mask = df['category'].isin(ip_categories)
ip_data = compute_bin_metrics(df[ip_mask])

plt.figure(figsize=(12, 7))

x_overall = overall['bin_mean_conf']
y_overall = overall['bin_actual_acc']

x_color = color_data['bin_mean_conf']
y_color = color_data['bin_actual_acc']

x_ip = ip_data['bin_mean_conf']
y_ip = ip_data['bin_actual_acc']

min_x = min(x_overall.min(), x_color.min(), x_ip.min())
max_x = max(x_overall.max(), x_color.max(), x_ip.max())
plt.plot([min_x, max_x], [min_x, max_x], 'k--', alpha=0.3, label='y = x (理想对角线)')

plt.plot(x_overall, y_overall, 'o-', color='#1f4e79', linewidth=2.5,
         markersize=8, label='全量数据 (Overall)')

for i, row in overall.iterrows():
    bin_label = row['bin'] + 1
    plt.annotate(
        f'Q{int(bin_label)}',
        xy=(row['bin_mean_conf'], row['bin_actual_acc']),
        xytext=(6, 10),
        textcoords='offset points',
        fontsize=9,
        color='#1f4e79',
        fontweight='bold',
    )

plt.plot(x_color, y_color, 'o--', color='#2ca02c', linewidth=2,
         markersize=7, label='颜色类目 (Color)')

plt.plot(x_ip, y_ip, 'o--', color='#d62728', linewidth=2,
         markersize=7, label='IP联名/联名款/限定 (IP/Limited)')

plt.xlabel('模型预测平均置信度 (bin_mean_conf)', fontsize=13)
plt.ylabel('实际准确率 (bin_actual_acc)', fontsize=13)
plt.title('基于等频分桶的可靠性图 (Quantile-based Reliability Diagram)', fontsize=15)
plt.legend(fontsize=12, loc='upper left')

for i in range(len(overall)):
    overconf = x_overall.iloc[i] - y_overall.iloc[i]
    plt.annotate(
        f'过度自信\n{overconf:+.3f}',
        xy=(x_overall.iloc[i], y_overall.iloc[i]),
        xytext=(0, 20),
        textcoords='offset points',
        fontsize=8,
        color='#888888',
        ha='center',
    )

plt.tight_layout()
plt.savefig('images/reliability_diagram.png', dpi=150)
print("\n可靠性图已保存至: images/reliability_diagram.png\n")

last_two = overall.iloc[-2:]
print("=" * 70)
print("高分段分析（最后两个桶）")
print("=" * 70)
for _, row in last_two.iterrows():
    bin_idx = int(row['bin']) + 1
    bin_min = row['bin_mean_conf']
    actual = row['bin_actual_acc']
    n_sample = int(row['bin_count'])
    overconf_gap = bin_min - actual
    false_positives = round(overconf_gap * n_sample)
    fp_rate = overconf_gap * 100
    print(f"\nQ{bin_idx} 桶:")
    print(f"  桶内样本量: {n_sample}")
    print(f"  平均置信度: {bin_min:.4f}")
    print(f"  实际准确率: {actual:.4f}")
    print(f"  垂直偏差 (y=x - actual): {overconf_gap:.4f}")
    print(f"  估算错误通过数: ~{false_positives} / {n_sample} ({fp_rate:.1f}%)")
    print(f"  解读: 该桶中约 {fp_rate:.1f}% 的样本被过度自信 \"蒙混过关\"")

print("\n" + "=" * 70)
print("总体结论")
print("=" * 70)
total_fp = sum(round((row['bin_mean_conf'] - row['bin_actual_acc']) * row['bin_count'])
               for _, row in last_two.iterrows())
total_n = int(last_two['bin_count'].sum())
print(f"高分段两个桶合计: {total_n} 个样本")
print(f"估算被 \"蒙混过关\" 的错误数据: ~{total_fp} 条")
print(f"整体错误率: {total_fp/total_n*100:.1f}%")
