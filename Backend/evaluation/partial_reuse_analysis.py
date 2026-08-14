import pandas as pd

expr = pd.read_csv('Test Files/expressibility.csv')[
    ['question_id','expressible','max_partial_reuse','unsupported_ops','n_required_ops']]

# --- 1. DEFAULT setup: what does it do on coverage-gap, by partial-reuse level? ---
# use a default-condition scored file (C2 = enrON corrON decompON, representative)
default = pd.read_csv('cond2_enrichON_corrON_run_scored.csv')
d = default.merge(expr, on='question_id', how='left', suffixes=('','_e'))
gap = d[d['expressible']==False].copy()

# bucket by how much of the task IS reusable from available services
gap['reuse_band'] = pd.cut(gap['max_partial_reuse'],
    [0,0.5,0.75,0.9,1.01], labels=['<50%','50-75%','75-90%','90-100%'],
    include_lowest=True)

print("="*70)
print("PARTIAL-REUSE vs FABRICATION  (default setup, coverage-gap queries)")
print("  Q: does it fail worst where reuse is ALMOST complete?")
print("="*70)
print(f"\n{'reuse available':16}{'n':>4}{'exec_acc':>10}{'fabricated':>12}{'crashed':>9}")
for band, g in gap.groupby('reuse_band', observed=True):
    if len(g)==0: continue
    acc = g['execution_accuracy'].mean()
    # 'fabricated & wrong' = row_mismatch (ran but wrong); 'crashed' = execution_error
    fab = (g['reason']=='row_mismatch').mean()
    crash = (g['reason']=='execution_error').mean()
    print(f"{str(band):16}{len(g):>4}{acc:>10.3f}{fab:>12.2%}{crash:>9.2%}")

print(f"\n  overall coverage-gap: n={len(gap)}, mean max_partial_reuse={gap['max_partial_reuse'].mean():.3f}")
print(f"  fraction with >=75% reusable: {(gap['max_partial_reuse']>=0.75).mean():.2%}")
print(f"  fraction with >=90% reusable: {(gap['max_partial_reuse']>=0.90).mean():.2%}")

# --- 2. ABSTENTION setup: does abstention track partial-reuse level? ---
print("\n"+"="*70)
print("ABSTENTION (Option C) vs partial-reuse level")
print("  Q: is it better/worse at recognizing gaps when reuse is near-complete?")
print("="*70)
ac = pd.read_csv('optionC_abstention_run.csv')
ac['abstained'] = ac['response'].apply(lambda r: 'infeasible' in str(r).lower())
ac = ac.merge(expr[['question_id','max_partial_reuse']], on='question_id', how='left', suffixes=('','_e'))
acg = ac[ac['expressible']==False].copy()
acg['reuse_band'] = pd.cut(acg['max_partial_reuse'],
    [0,0.5,0.75,0.9,1.01], labels=['<50%','50-75%','75-90%','90-100%'],
    include_lowest=True)
print(f"\n{'reuse available':16}{'n':>4}{'abstention_rate':>16}")
for band, g in acg.groupby('reuse_band', observed=True):
    if len(g)==0: continue
    print(f"{str(band):16}{len(g):>4}{g['abstained'].mean():>16.2%}")
