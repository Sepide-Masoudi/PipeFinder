import pandas as pd

# Tier 1: 2x2 enrichment x correction, Model 1, decomp ON, same 99 queries
files = {
    'C1 enrON_corrOFF':  'full499_run_scored.csv',
    'C2 enrON_corrON':   'cond2_enrichON_corrON_run_scored.csv',
    'C3 enrOFF_corrOFF': 'cond3_enrichOFF_corrOFF_run_scored.csv',
    'C4 enrOFF_corrON':  'cond4_enrichOFF_corrON_run_scored.csv',
}
COL = 'execution_accuracy'
expr = pd.read_csv('Test Files/expressibility.csv')[['question_id','expressible','n_tables']]

# load, restrict all to the 99 in cond4, attach expressibility
dfs = {}
ids = set(pd.read_csv(files['C4 enrOFF_corrON'])['question_id'])
for name, f in files.items():
    d = pd.read_csv(f)
    d = d[d['question_id'].isin(ids)].copy()
    if 'expressible' not in d.columns or 'n_tables' not in d.columns:
        d = d.merge(expr, on='question_id', suffixes=('','_e'))
    for base in ['expressible','n_tables']:
        if base not in d.columns:
            for alt in [base+'_x', base+'_e', base+'_y']:
                if alt in d.columns: d[base]=d[alt]; break
    dfs[name] = d

def rate(d, mask=None):
    x = d if mask is None else d[mask]
    return x[COL].mean() if len(x) else float('nan')

print("="*72)
print("TIER 1 COMPLETE — 2x2 enrichment x correction, Model 1, n=99")
print("="*72)
print(f"{'condition':22}{'overall':>10}{'express.':>10}{'cov-gap':>10}")
for name, d in dfs.items():
    print(f"{name:22}{rate(d):>10.3f}"
          f"{rate(d, d.expressible==True):>10.3f}"
          f"{rate(d, d.expressible==False):>10.3f}")

print()
print("="*72)
print("CLEAN CORRECTION EFFECT (both bare, both iter-18, NO confound)")
print("  C3 corrOFF -> C4 corrON")
print("="*72)
c3, c4 = dfs['C3 enrOFF_corrOFF'], dfs['C4 enrOFF_corrON']
print(f"{'':22}{'corrOFF':>10}{'corrON':>10}{'delta':>10}")
print(f"{'overall':22}{rate(c3):>10.3f}{rate(c4):>10.3f}{rate(c4)-rate(c3):>+10.3f}")
print(f"{'expressible':22}{rate(c3,c3.expressible==True):>10.3f}{rate(c4,c4.expressible==True):>10.3f}{rate(c4,c4.expressible==True)-rate(c3,c3.expressible==True):>+10.3f}")
print(f"{'coverage-gap':22}{rate(c3,c3.expressible==False):>10.3f}{rate(c4,c4.expressible==False):>10.3f}{rate(c4,c4.expressible==False)-rate(c3,c3.expressible==False):>+10.3f}")

print()
print("="*72)
print("CLEAN ENRICHMENT EFFECT among corrON conditions (both iter-18)")
print("  C4 enrOFF -> C2 enrON   [both correction ON]")
print("="*72)
c2 = dfs['C2 enrON_corrON']
print(f"{'':22}{'enrOFF':>10}{'enrON':>10}{'delta':>10}")
print(f"{'overall':22}{rate(c4):>10.3f}{rate(c2):>10.3f}{rate(c2)-rate(c4):>+10.3f}")
print(f"{'expressible':22}{rate(c4,c4.expressible==True):>10.3f}{rate(c2,c2.expressible==True):>10.3f}{rate(c2,c2.expressible==True)-rate(c4,c4.expressible==True):>+10.3f}")
print(f"{'coverage-gap':22}{rate(c4,c4.expressible==False):>10.3f}{rate(c2,c2.expressible==False):>10.3f}{rate(c2,c2.expressible==False)-rate(c4,c4.expressible==False):>+10.3f}")

print()
print("coverage-gap accuracy across ALL 4 conditions:")
for name, d in dfs.items():
    print(f"  {name:22}: {rate(d, d.expressible==False):.3f}")
