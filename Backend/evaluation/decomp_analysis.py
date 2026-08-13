import pandas as pd

# clean decomposition pairs (all iter-18, differ only in decomp):
#   C2 (decompON) vs C6 (decompOFF)  [enrON, corrON]
#   (C3 vs C7, C4 vs C8 come once 7,8 are run)
pairs = [
    ('enrON_corrON', 'cond2_enrichON_corrON_run_scored.csv', 'cond6_enrichON_corrON_decompOFF_run_scored.csv'),
]
COL = 'execution_accuracy'
expr = pd.read_csv('Test Files/expressibility.csv')[['question_id','expressible','n_tables','max_partial_reuse']]

def prep(f):
    d = pd.read_csv(f)
    if 'expressible' not in d.columns:
        d = d.merge(expr, on='question_id', suffixes=('','_e'))
    else:
        d = d.merge(expr[['question_id','max_partial_reuse']], on='question_id', how='left', suffixes=('','_e'))
    for b in ['expressible','n_tables']:
        if b not in d.columns:
            for a in [b+'_x',b+'_e',b+'_y']:
                if a in d.columns: d[b]=d[a]; break
    return d

def rate(d,m=None):
    x=d if m is None else d[m]
    return x[COL].mean() if len(x) else float('nan')

for label, fon, foff in pairs:
    on, off = prep(fon), prep(foff)
    ids = set(off['question_id']); on = on[on['question_id'].isin(ids)]
    print("="*66)
    print(f"DECOMPOSITION EFFECT [{label}] : decompON -> decompOFF")
    print("="*66)
    print(f"{'':22}{'ON':>10}{'OFF':>10}{'delta':>10}")
    print(f"{'overall':22}{rate(on):>10.3f}{rate(off):>10.3f}{rate(off)-rate(on):>+10.3f}")
    for val,lab in [(True,'expressible'),(False,'coverage-gap')]:
        print(f"{lab:22}{rate(on,on.expressible==val):>10.3f}{rate(off,off.expressible==val):>10.3f}{rate(off,off.expressible==val)-rate(on,on.expressible==val):>+10.3f}")
    print("  --- by n_tables ---")
    for nt in sorted(off['n_tables'].dropna().unique()):
        o,f = on[on.n_tables==nt], off[off.n_tables==nt]
        if len(f)==0: continue
        print(f"  {str(int(nt))+' prod (n='+str(len(f))+')':20}{rate(o):>10.3f}{rate(f):>10.3f}{rate(f)-rate(o):>+10.3f}")

# ---- BONUS: partial-reuse stratification on coverage-gap (Option 1) ----
print()
print("="*66)
print("PARTIAL-REUSE on COVERAGE-GAP queries (C2, enrON_corrON, decompON)")
print("  does behaviour differ by how much of the task IS reusable?")
print("="*66)
c2 = prep('cond2_enrichON_corrON_run_scored.csv')
gap = c2[c2.expressible==False].copy()
gap['bucket'] = pd.cut(gap['max_partial_reuse'], [0,0.33,0.66,1.01],
                       labels=['0-33%','33-66%','66-100%'], include_lowest=True)
for b, g in gap.groupby('bucket'):
    if len(g)==0: continue
    reasons = dict(g['reason'].value_counts())
    print(f"  partial-reuse {b} (n={len(g)}): acc={g[COL].mean():.3f}")
    print(f"      reasons: {reasons}")
