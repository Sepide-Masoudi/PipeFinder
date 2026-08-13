import pandas as pd

# All 8 conditions. C1 = n=143 baseline (iter-25), C2-C8 = iter-18.
conds = {
 'C1 enrON  corrOFF decompON ': ('full499_run_scored.csv', 25),
 'C2 enrON  corrON  decompON ': ('cond2_enrichON_corrON_run_scored.csv', 18),
 'C3 enrOFF corrOFF decompON ': ('cond3_enrichOFF_corrOFF_run_scored.csv', 18),
 'C4 enrOFF corrON  decompON ': ('cond4_enrichOFF_corrON_run_scored.csv', 18),
 'C5 enrON  corrOFF decompOFF': ('cond5_enrichON_corrOFF_decompOFF_run_scored.csv', 18),
 'C6 enrON  corrON  decompOFF': ('cond6_enrichON_corrON_decompOFF_run_scored.csv', 18),
 'C7 enrOFF corrOFF decompOFF': ('cond7_enrichOFF_corrOFF_decompOFF_run_scored.csv', 18),
 'C8 enrOFF corrON  decompOFF': ('cond8_enrichOFF_corrON_decompOFF_run_scored.csv', 18),
}
COL='execution_accuracy'
expr = pd.read_csv('Test Files/expressibility.csv')[['question_id','expressible','n_tables']]

# fixed 99-query set
ids = set(pd.read_csv('cond8_enrichOFF_corrON_decompOFF_run_scored.csv')['question_id'])

def load(f):
    d = pd.read_csv(f)
    d = d[d['question_id'].isin(ids)].copy()
    if 'expressible' not in d.columns:
        d = d.merge(expr, on='question_id', suffixes=('','_e'))
    for b in ['expressible','n_tables']:
        if b not in d.columns:
            for a in [b+'_x',b+'_e',b+'_y']:
                if a in d.columns: d[b]=d[a]; break
    return d

D = {k: load(v[0]) for k,v in conds.items()}
def rate(d,m=None):
    x=d if m is None else d[m]; return x[COL].mean() if len(x) else float('nan')

print("="*78)
print("MASTER TABLE — 8 conditions, Model 1, n=99 (C1 baseline at iter-25; rest iter-18)")
print("="*78)
print(f"{'condition':30}{'overall':>9}{'express':>9}{'covgap':>9}{'iter':>6}")
for k,(f,it) in conds.items():
    d=D[k]
    print(f"{k:30}{rate(d):>9.3f}{rate(d,d.expressible==True):>9.3f}{rate(d,d.expressible==False):>9.3f}{it:>6}")

print()
print("="*78)
print("CLEAN AXIS EFFECTS (all iter-18, so no iteration confound)")
print("="*78)

def eff(name, a, b):  # b - a
    da, db = D[a], D[b]
    print(f"\n{name}")
    print(f"  {'':16}{'A':>9}{'B':>9}{'delta':>9}")
    print(f"  {'overall':16}{rate(da):>9.3f}{rate(db):>9.3f}{rate(db)-rate(da):>+9.3f}")
    print(f"  {'expressible':16}{rate(da,da.expressible==True):>9.3f}{rate(db,db.expressible==True):>9.3f}{rate(db,db.expressible==True)-rate(da,da.expressible==True):>+9.3f}")
    print(f"  {'coverage-gap':16}{rate(da,da.expressible==False):>9.3f}{rate(db,db.expressible==False):>9.3f}{rate(db,db.expressible==False)-rate(da,da.expressible==False):>+9.3f}")

print("\n--- CORRECTION effect (OFF->ON), held at each enrich/decomp combo ---")
eff("enrON,  decompON  : C1->C2  (NOTE C1 iter-25, confounded)", 'C1 enrON  corrOFF decompON ', 'C2 enrON  corrON  decompON ')
eff("enrOFF, decompON  : C3->C4  [clean]", 'C3 enrOFF corrOFF decompON ', 'C4 enrOFF corrON  decompON ')
eff("enrON,  decompOFF : C5->C6  [clean]", 'C5 enrON  corrOFF decompOFF', 'C6 enrON  corrON  decompOFF')
eff("enrOFF, decompOFF : C7->C8  [clean]", 'C7 enrOFF corrOFF decompOFF', 'C8 enrOFF corrON  decompOFF')

print("\n--- ENRICHMENT effect (ON->OFF), held at each corr/decomp combo ---")
eff("corrON,  decompON  : C2->C4  [clean]", 'C2 enrON  corrON  decompON ', 'C4 enrOFF corrON  decompON ')
eff("corrOFF, decompOFF : C5->C7  [clean]", 'C5 enrON  corrOFF decompOFF', 'C7 enrOFF corrOFF decompOFF')
eff("corrON,  decompOFF : C6->C8  [clean]", 'C6 enrON  corrON  decompOFF', 'C8 enrOFF corrON  decompOFF')

print("\n--- DECOMPOSITION effect (ON->OFF), held at each enrich/corr combo ---")
eff("enrON,  corrON  : C2->C6  [clean]", 'C2 enrON  corrON  decompON ', 'C6 enrON  corrON  decompOFF')
eff("enrOFF, corrOFF : C3->C7  [clean]", 'C3 enrOFF corrOFF decompON ', 'C7 enrOFF corrOFF decompOFF')
eff("enrOFF, corrON  : C4->C8  [clean]", 'C4 enrOFF corrON  decompON ', 'C8 enrOFF corrON  decompOFF')

print()
print("="*78)
print("COVERAGE-GAP accuracy across ALL 8 conditions (the headline):")
for k in conds:
    d=D[k]; print(f"  {k:30}: {rate(d,d.expressible==False):.3f}")
