import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.isotonic import IsotonicRegression
from statsmodels.stats.proportion import proportion_confint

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

shuffle_idx = np.random.permutation(len(df))
train_idx = shuffle_idx[:n//2]
test_idx = shuffle_idx[n//2:]

iso_reg = IsotonicRegression(out_of_bounds="clip")
iso_reg.fit(df.loc[train_idx, 'llm_raw_confidence'], df.loc[train_idx, 'ground_truth'])
df['calibrated_prob'] = iso_reg.transform(df['llm_raw_confidence'])

C_human = 0.5
C_llm = 0.0
P_base = 1.0
Beta = 0.002
Baseline_Cost = n * C_human

print("=" * 80)
print("【商业参数设定】")
print("=" * 80)
print(f"  C_human (人工成本): {C_human}")
print(f"  C_llm (大模型调用成本): {C_llm}")
print(f"  P_base (单条错误基础折损): {P_base}")
print(f"  Beta (二次型系统污染系数): {Beta}")
print(f"  Baseline_Cost (全人工成本): {Baseline_Cost:.1f} 元")

def run_routing_at_target(target_acc, df, categories):
    n_pass_total = 0
    n_review_total = 0
    n_errors_total = 0
    per_cat = {}

    for cat in categories:
        cat_mask = df['category'] == cat
        cat_df = df[cat_mask].copy()
        cat_n = len(cat_df)

        if cat_n < 30:
            per_cat[cat] = {
                'n_pass': 0, 'n_review': cat_n, 'n_errors': 0,
                'threshold': 1.1, 'auto_threshold': 1.1,
            }
            n_review_total += cat_n
            continue

        cat_df['bin'] = pd.qcut(cat_df['calibrated_prob'], q=5, labels=False, duplicates='drop')

        wilson_vals = []
        for b in sorted(cat_df['bin'].dropna().unique()):
            bin_mask = cat_df['bin'] == b
            bin_data = cat_df[bin_mask]
            if len(bin_data) < 5:
                continue
            successes = int(bin_data['ground_truth'].sum())
            total = len(bin_data)
            try:
                lower, _ = proportion_confint(successes, total, alpha=0.05, method='wilson')
                wilson_vals.append(lower)
            except:
                wilson_vals.append(0.0)

        wilson_75th = np.percentile(wilson_vals, 75) if wilson_vals else 0.0

        if wilson_75th >= target_acc:
            n_bins_cat = max(2, cat_n // 1000)
            try:
                cat_df_fine = cat_df.copy()
                cat_df_fine['bin_fine'] = pd.qcut(cat_df_fine['calibrated_prob'], q=n_bins_cat, labels=False, duplicates='drop')
            except:
                cat_df_fine = cat_df.copy()
                cat_df_fine['bin_fine'] = cat_df_fine['bin']

            bin_wilson_fine = {}
            for b in sorted(cat_df_fine['bin_fine'].dropna().unique()):
                bin_mask = cat_df_fine['bin_fine'] == b
                bin_data = cat_df_fine[bin_mask]
                if len(bin_data) < 5:
                    continue
                successes = int(bin_data['ground_truth'].sum())
                total = len(bin_data)
                try:
                    lower, _ = proportion_confint(successes, total, alpha=0.05, method='wilson')
                    bin_wilson_fine[b] = lower
                except:
                    pass

            qualified = [b for b, w in bin_wilson_fine.items() if w >= target_acc]
            if qualified:
                auto_threshold = cat_df_fine.loc[cat_df_fine['bin_fine'].isin(qualified), 'calibrated_prob'].min()
                pass_mask = cat_df_fine['calibrated_prob'] >= auto_threshold
                n_pass = pass_mask.sum()
                n_review = cat_n - n_pass
                n_errors = ((pass_mask) & (cat_df_fine['ground_truth'] == 0)).sum()
            else:
                auto_threshold = 1.1
                n_pass = 0
                n_review = cat_n
                n_errors = 0
        else:
            auto_threshold = 1.1
            n_pass = 0
            n_review = cat_n
            n_errors = 0

        per_cat[cat] = {
            'n_pass': int(n_pass),
            'n_review': int(n_review),
            'n_errors': int(n_errors),
            'auto_threshold': auto_threshold,
        }
        n_pass_total += int(n_pass)
        n_review_total += int(n_review)
        n_errors_total += int(n_errors)

    total_error_cost = (n_errors_total * P_base) + (Beta * (n_errors_total ** 2))
    p_effective = total_error_cost / n_errors_total if n_errors_total > 0 else 0.0
    total_cost = (n_review_total * C_human) + total_error_cost
    automation_rate = n_pass_total / n if n > 0 else 0.0

    return {
        'n_pass': n_pass_total,
        'n_review': n_review_total,
        'n_errors': n_errors_total,
        'total_error_cost': total_error_cost,
        'p_effective': p_effective,
        'total_cost': total_cost,
        'automation_rate': automation_rate,
        'per_cat': per_cat,
    }

results = []

target_range = np.arange(0.75, 0.9801, 0.01)

for target_acc in target_range:
    target_acc = round(target_acc, 2)
    res = run_routing_at_target(target_acc, df, categories)
    res['target_acc'] = target_acc
    results.append(res)

results_df = pd.DataFrame(results)

min_idx = results_df['total_cost'].idxmin()
best = results_df.loc[min_idx]
best_target = best['target_acc']
best_per_cat = best['per_cat']

best_pass_mask = pd.Series([False] * n, index=df.index)
for cat in categories:
    cat_idx = df[df['category'] == cat].index
    threshold = best_per_cat[cat]['auto_threshold']
    if threshold < 1.0:
        cat_pass = df.loc[cat_idx, 'calibrated_prob'] >= threshold
        best_pass_mask.loc[cat_idx] = cat_pass

pass_df = df[best_pass_mask].copy()

print("\n" + "=" * 80)
print("【终极商业决策报告】")
print("=" * 80)
print(f"\n  最优红线 (Target Accuracy): {best_target:.2f}")
print(f"  最优总成本: {best['total_cost']:.2f} 元")
print(f"  全人工基准成本: {Baseline_Cost:.2f} 元")
print(f"  节省金额: {Baseline_Cost - best['total_cost']:.2f} 元")
print(f"  节省比例: {(Baseline_Cost - best['total_cost'])/Baseline_Cost*100:.1f}%")
print(f"\n  自动化率: {best['automation_rate']*100:.1f}%")
print(f"  PASS 免检直通数: {int(best['n_pass'])}")
print(f"  REVIEW 人工复核数: {int(best['n_review'])}")
print(f"\n  入库绝对错误数: {int(best['n_errors'])}")
print(f"  单条错误有效惩罚价 (P_effective): {best['p_effective']:.4f} 元")
print(f"  其中: 基础折损 = {int(best['n_errors']) * P_base:.2f}, 二次污染 = {Beta * (int(best['n_errors']) ** 2):.2f}")
print(f"\n  与全人工相比: 节省了 {int(best['n_review']) * C_human:.2f} 元人工费，")
print(f"  但付出了 {best['total_error_cost']:.2f} 元的错误代价")

print("\n" + "=" * 80)
print("【质量三对照】最优决策点质量分布表")
print("=" * 80)

llm_raw_mean = pass_df['llm_raw_confidence'].mean() if len(pass_df) > 0 else 0.0
cal_prob_mean = pass_df['calibrated_prob'].mean() if len(pass_df) > 0 else 0.0
gt_mean = pass_df['ground_truth'].mean() if len(pass_df) > 0 else 0.0
overconf_gap = llm_raw_mean - gt_mean

print(f"\n  Target Accuracy = {best_target:.2f}  |  PASS 样本数 = {len(pass_df)}")
print()
print(f"  {'指标':<25s} {'数值':>10s} {'说明':<35s}")
print("  " + "-" * 75)
print(f"  {'LLM 原始宣称准确率':<25s} {llm_raw_mean:>10.4f} {'PASS 组 llm_raw_confidence 均值':<35s}")
print(f"  {'统计校准预测准确率':<25s} {cal_prob_mean:>10.4f} {'PASS 组 calibrated_prob 均值':<35s}")
print(f"  {'最终入库真实准确率':<25s} {gt_mean:>10.4f} {'PASS 组 ground_truth 真实均值':<35s}")
print(f"  {'目标质量红线 (Wilson LB)':<25s} {best_target:>10.4f} {'设定的最低安全水位':<35s}")
print(f"  {'过度自信 Gap':<25s} {overconf_gap:>10.4f} {'LLM 原始宣称 - 真实准确率':<35s}")
print()

print("  --- 按类目分解 ---")
print(f"  {'类目':<8s} {'PASS 数':>8s} {'LLM 宣称':>10s} {'校准预测':>10s} {'真实准确':>10s} {'过度自信 Gap':>13s}")
print("  " + "-" * 65)
for cat in categories:
    cat_pass_df = pass_df[pass_df['category'] == cat]
    if len(cat_pass_df) == 0:
        print(f"  {cat:<8s} {0:>8d} {'—':>10s} {'—':>10s} {'—':>10s} {'—':>13s}")
        continue
    lr = cat_pass_df['llm_raw_confidence'].mean()
    cp = cat_pass_df['calibrated_prob'].mean()
    gt = cat_pass_df['ground_truth'].mean()
    gap = lr - gt
    print(f"  {cat:<8s} {len(cat_pass_df):>8d} {lr:>10.4f} {cp:>10.4f} {gt:>10.4f} {gap:>13.4f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

ax1_left = ax1.twinx()

x = results_df['target_acc']
y_cost = results_df['total_cost']
y_auto = results_df['automation_rate'] * 100

ax1.plot(x, y_cost, 'b-', linewidth=3, label='Total Cost (元)')
ax1.axhline(y=Baseline_Cost, color='gray', linestyle='--', linewidth=1.5,
            label=f'全人工基准 {Baseline_Cost:.0f} 元')

best_color = best['target_acc']
best_cost = best['total_cost']
ax1.axvline(x=best_color, color='red', linestyle=':', linewidth=2, alpha=0.7)
ax1.scatter([best_color], [best_cost], color='red', s=150, zorder=5, edgecolors='white', linewidth=2)
ax1.text(best_color, best_cost + 100,
         f'最优红线={best_color:.2f}\n成本={best_cost:.0f} 元',
         ha='center', fontsize=11, fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85))

ax1_left.plot(x, y_auto, 'g--', linewidth=2, label='Automation Rate (%)')

ax1.set_xlabel('Target Accuracy (Wilson 下限红线)', fontsize=13)
ax1.set_ylabel('总成本 Total Cost (元)', fontsize=13, color='b')
ax1.set_title('推荐算法上游：基于绝对错误量的二次型惩罚寻优', fontsize=15, fontweight='bold')
ax1_left.set_ylabel('自动化率 Automation Rate (%)', fontsize=13, color='g')

ax1.tick_params(axis='y', labelcolor='b')
ax1_left.tick_params(axis='y', labelcolor='g')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_left.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10)

ax2_left = ax2.twinx()

x2 = results_df['target_acc']
y_errors = results_df['n_errors']
y_peff = results_df['p_effective']

ax2_left.bar(x2, y_errors, width=0.015, color='steelblue', alpha=0.7, label='绝对错误数 n_errors')
ax2_left.axvline(x=best_color, color='red', linestyle=':', linewidth=2, alpha=0.7)

ax2.plot(x2, y_peff, 'r-', linewidth=2.5, marker='o', markersize=5, label='P_effective (单条有效惩罚)')
ax2.scatter([best_color], [best['p_effective']], color='red', s=100, zorder=5, edgecolors='white', linewidth=2)

ax2_left.set_xlabel('Target Accuracy (Wilson 下限红线)', fontsize=13)
ax2_left.set_ylabel('入库绝对错误数 n_errors', fontsize=13, color='steelblue')
ax2.set_ylabel('单条有效惩罚价 P_effective (元)', fontsize=13, color='r')
ax2_left.tick_params(axis='y', labelcolor='steelblue')
ax2.tick_params(axis='y', labelcolor='r')

lines_bar, labels_bar = ax2_left.get_legend_handles_labels()
lines_line, labels_line = ax2.get_legend_handles_labels()
ax2.legend(lines_bar + lines_line, labels_bar + labels_line, loc='best', fontsize=10)

plt.tight_layout()
plt.savefig('images/recsys_optimization.png', dpi=150)
print("\n优化图已保存至: recsys_optimization.png")

fig2, ax3 = plt.subplots(figsize=(14, 8))
ax3.axis('off')

table_data = [
    ['最优红线 (Target Accuracy)', f'{best_target:.2f}', ''],
    ['总成本', f'{best["total_cost"]:.2f} 元', f'节省 {Baseline_Cost - best["total_cost"]:.2f} 元 ({(Baseline_Cost - best["total_cost"])/Baseline_Cost*100:.1f}%)'],
    ['自动化率', f'{best["automation_rate"]*100:.1f}%', f'PASS={int(best["n_pass"])}  REVIEW={int(best["n_review"])}'],
    ['入库绝对错误数', f'{int(best["n_errors"])} 条', f'P_effective = {best["p_effective"]:.4f} 元/条'],
    ['基础折损', f'{int(best["n_errors"]) * P_base:.2f} 元', f'单次错误直接折损 (n_errors × {P_base})'],
    ['二次污染', f'{Beta * (int(best["n_errors"]) ** 2):.2f} 元', f'系统性扩散代价 (Beta x n_errors^2)'],
    ['LLM 宣称准确率', f'{llm_raw_mean:.4f}', 'PASS 组 llm_raw_confidence 均值'],
    ['统计校准预测准确率', f'{cal_prob_mean:.4f}', 'PASS 组 calibrated_prob 均值'],
    ['最终入库真实准确率', f'{gt_mean:.4f}', 'PASS 组 ground_truth 真实均值'],
    ['过度自信 Gap', f'{overconf_gap:+.4f}', 'LLM 宣称 - 真实准确率'],
]

table = ax3.table(cellText=table_data,
                  colLabels=['指标', '数值', '说明'],
                  colWidths=[0.28, 0.18, 0.54],
                  cellLoc='center',
                  loc='center',
                  bbox=[0, 0.05, 1, 0.9])

table.auto_set_font_size(False)
table.set_fontsize(12)

for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor('#1f4e79')
        cell.set_text_props(color='white', fontweight='bold')
    elif row % 2 == 0:
        cell.set_facecolor('#e8f4f8')
    else:
        cell.set_facecolor('#f5f9fc')
    cell.set_edgecolor('#d0e0e8')

category_table_rows = []
for cat in categories:
    cat_pass_df = pass_df[pass_df['category'] == cat]
    if len(cat_pass_df) == 0:
        category_table_rows.append([cat, '—', '—', '—', '—'])
    else:
        lr = cat_pass_df['llm_raw_confidence'].mean()
        cp = cat_pass_df['calibrated_prob'].mean()
        gt = cat_pass_df['ground_truth'].mean()
        gap = lr - gt
        category_table_rows.append([cat, f'{len(cat_pass_df)}', f'{lr:.4f}', f'{gt:.4f}', f'{gap:+.4f}'])

if category_table_rows:
    cat_table = ax3.table(cellText=category_table_rows,
                          colLabels=['类目', 'PASS数', 'LLM宣称', '真实准确率', '过度自信Gap'],
                          colWidths=[0.12, 0.10, 0.15, 0.18, 0.20],
                          cellLoc='center',
                          loc='center',
                          bbox=[0, -0.35, 1, 0.3])
    cat_table.auto_set_font_size(False)
    cat_table.set_fontsize(11)
    for (row, col), cell in cat_table.get_celld().items():
        if row == 0:
            cell.set_facecolor('#1f4e79')
            cell.set_text_props(color='white', fontweight='bold')
        elif row % 2 == 0:
            cell.set_facecolor('#e8f4f8')
        else:
            cell.set_facecolor('#f5f9fc')
        cell.set_edgecolor('#d0e0e8')

ax3.set_title('推荐系统上游质量管控 — 最优决策点质量分布表', fontsize=16, fontweight='bold', pad=20, color='#1f4e79')
plt.savefig('images/quality_report.png', dpi=150, bbox_inches='tight')
print("质量报告图已保存至: images/quality_report.png")
