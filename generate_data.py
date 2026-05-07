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

df.to_pickle('df_data.pkl')

print("=" * 60)
print("数据预览 (前10行)")
print("=" * 60)
print(df.head(10).to_string(index=False))
print()

print("=" * 60)
print("数据统计摘要")
print("=" * 60)
print(df[['llm_raw_confidence', 'true_rate', 'final_prob', 'ground_truth']].describe().to_string())
print()

print("=" * 60)
print("各 category 计数")
print("=" * 60)
print(df['category'].value_counts().to_string())
print()

print("=" * 60)
print("各 category 的 ground_truth 均值 (准确率)")
print("=" * 60)
cat_means = df.groupby('category')['ground_truth'].mean().sort_values(ascending=False)
print(cat_means.to_string())
print()

plt.figure(figsize=(10, 6))
ax = sns.barplot(x=cat_means.index, y=cat_means.values, palette='viridis', hue=cat_means.index, legend=False)

ax.set_xlabel('Category', fontsize=13)
ax.set_ylabel('ground_truth 均值 (准确率)', fontsize=13)
ax.set_title('按 Category 分组的 ground_truth 均值', fontsize=15)

for i, v in enumerate(cat_means.values):
    ax.text(i, v + 0.005, f'{v:.4f}', ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('images/category_accuracy.png', dpi=150)
print("\n图表已保存至: images/category_accuracy.png")
