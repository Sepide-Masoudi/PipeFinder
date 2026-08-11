import pandas as pd

c2 = pd.read_csv('cond2_enrichON_corrON_run_scored.csv')   # enrich-ON, correct-ON
c1 = pd.read_csv('full499_run_scored.csv')                 # enrich-ON, correct-OFF (n=143)

ids = set(c2['question_id'])
c1 = c1[c1['question_id'].isin(ids)].copy()

COL = 'execution_accuracy'

# expressibility/n_tables: use if already present, else merge from expressibility.csv
need = [c for c in ['expressible','n_tables'] if c not in c2.columns or c not in c1.columns]
if need:
    expr = pd.read_csv('Test Files/expressibility.csv')[['question_id','expressible','n_tables']]
    if 'expressible' not in c2.columns or 'n_tables' not in c2.columns:
        c2 = c2.merge(expr, on='question_id', suffixes=('','_e'))
    if 'expressible' not in c1.columns or 'n_tables' not in c1.columns:
        c1 = c1.merge(expr, on='question_id', suffixes=('','_e'))

# normalise possible suffixed names
def fix(df):
    for base in ['expressible','n_tables']:
        if base not in df.columns:
            for alt in [base+'_x', base+'_e', base+'_y']:
                if alt in df.columns:
                    df[base] = df[alt]; break
    return df
c1, c2 = fix(c1), fix(c2)

def rate(df):
    return df[COL].mean() if len(df) else float('nan')

print("="*64)
print("CONDITION 1 (correct-OFF)  vs  CONDITION 2 (correct-ON)")
print("same", len(ids), "queries, enrichment ON in both, decomp ON in both")
print("="*64)
print(f"{'':22}{'C1 off':>10}{'C2 on':>10}{'delta':>10}")
o1, o2 = rate(c1), rate(c2)
print(f"{'OVERALL':22}{o1:>10.3f}{o2:>10.3f}{o2-o1:>+10.3f}")
print()
print("--- by expressibility ---")
for val, lab in [(True,'expressible'),(False,'coverage-gap')]:
    s1, s2 = c1[c1.expressible==val], c2[c2.expressible==val]
    print(f"{lab+' (n='+str(len(s2))+')':22}{rate(s1):>10.3f}{rate(s2):>10.3f}{rate(s2)-rate(s1):>+10.3f}")
print()
print("--- by n_tables (composition complexity) ---")
for nt in sorted(c2['n_tables'].dropna().unique()):
    s1, s2 = c1[c1.n_tables==nt], c2[c2.n_tables==nt]
    if len(s2)==0: continue
    print(f"{str(int(nt))+' products (n='+str(len(s2))+')':22}{rate(s1):>10.3f}{rate(s2):>10.3f}{rate(s2)-rate(s1):>+10.3f}")
print()
print("--- failure reason shift ---")
if 'reason' in c1.columns:
    print("C1 (off):", dict(c1['reason'].value_counts()))
print("C2 (on ):", dict(c2['reason'].value_counts()))
