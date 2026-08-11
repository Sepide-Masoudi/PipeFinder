import pandas as pd

# enrichment axis, both correction-OFF, both decomp-ON:
c1 = pd.read_csv('full499_run_scored.csv')                 # enrich-ON  (baseline, n=143)
c3 = pd.read_csv('cond3_enrichOFF_corrOFF_run_scored.csv') # enrich-OFF (bare)

ids = set(c3['question_id'])
c1 = c1[c1['question_id'].isin(ids)].copy()

COL = 'execution_accuracy'

def fix(df):
    if 'expressible' not in df.columns or 'n_tables' not in df.columns:
        expr = pd.read_csv('Test Files/expressibility.csv')[['question_id','expressible','n_tables']]
        df = df.merge(expr, on='question_id', suffixes=('','_e'))
    for base in ['expressible','n_tables']:
        if base not in df.columns:
            for alt in [base+'_x', base+'_e', base+'_y']:
                if alt in df.columns: df[base]=df[alt]; break
    return df
c1, c3 = fix(c1), fix(c3)

def rate(df): return df[COL].mean() if len(df) else float('nan')

print("="*66)
print("ENRICHMENT AXIS:  C1 enrich-ON  vs  C3 enrich-OFF")
print("same", len(ids), "queries, correction OFF in both, decomp ON in both")
print("="*66)
print(f"{'':24}{'ON':>10}{'OFF':>10}{'delta':>10}")
print(f"{'OVERALL':24}{rate(c1):>10.3f}{rate(c3):>10.3f}{rate(c3)-rate(c1):>+10.3f}")
print()
print("--- by expressibility ---")
for val,lab in [(True,'expressible'),(False,'coverage-gap')]:
    s1,s3 = c1[c1.expressible==val], c3[c3.expressible==val]
    print(f"{lab+' (n='+str(len(s3))+')':24}{rate(s1):>10.3f}{rate(s3):>10.3f}{rate(s3)-rate(s1):>+10.3f}")
print()
print("--- by n_tables ---")
for nt in sorted(c3['n_tables'].dropna().unique()):
    s1,s3 = c1[c1.n_tables==nt], c3[c3.n_tables==nt]
    if len(s3)==0: continue
    print(f"{str(int(nt))+' products (n='+str(len(s3))+')':24}{rate(s1):>10.3f}{rate(s3):>10.3f}{rate(s3)-rate(s1):>+10.3f}")
print()
print("--- failure reasons ---")
print("enrich-ON :", dict(c1['reason'].value_counts()) if 'reason' in c1.columns else 'n/a')
print("enrich-OFF:", dict(c3['reason'].value_counts()))
