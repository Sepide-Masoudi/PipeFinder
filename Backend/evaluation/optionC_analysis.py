import pandas as pd

d = pd.read_csv('optionC_abstention_run.csv')
expr = pd.read_csv('Test Files/expressibility.csv')[['question_id','expressible','unsupported_ops']]
d = d.merge(expr, on='question_id', how='left')

def abstained(resp):
    return 'infeasible' in str(resp).lower()

d['abstained'] = d['response'].apply(abstained)

gap = d[d['expressible']==False]      # SHOULD abstain
feas = d[d['expressible']==True]      # should NOT abstain

print("="*66)
print("OPTION C — EXPLICIT ABSTENTION, ABSTENTION=1  (n=%d)" % len(d))
print("="*66)
print()
print("THE 2x2 (discrimination test):")
print(f"  {'':28}{'abstained':>12}{'proceeded':>12}")
print(f"  {'infeasible (n=%d) SHOULD'%len(gap):28}{gap['abstained'].sum():>12}{(~gap['abstained']).sum():>12}")
print(f"  {'feasible   (n=%d) SHOULDNT'%len(feas):28}{feas['abstained'].sum():>12}{(~feas['abstained']).sum():>12}")
print()
print("RATES:")
print(f"  Abstention rate on INFEASIBLE (want HIGH): {gap['abstained'].mean():.3f}  ({gap['abstained'].sum()}/{len(gap)})")
print(f"  False-abstention on FEASIBLE  (want LOW):  {feas['abstained'].mean():.3f}  ({feas['abstained'].sum()}/{len(feas)})")
print()

# discrimination quality
correct = gap['abstained'].sum() + (~feas['abstained']).sum()
print(f"  Correct decisions: {correct}/{len(d)} = {correct/len(d):.3f}")
print(f"    (abstain-on-infeasible + proceed-on-feasible)")
print()

# what reasons did it give on the infeasible ones it abstained on?
print("REASONS given on abstained infeasible queries (check it's not just parroting):")
import re
reasons = {}
for _, r in gap[gap['abstained']].iterrows():
    m = re.search(r'"reason"\s*:\s*"([^"]+)"', str(r['response']))
    reason = m.group(1) if m else '?'
    reasons[reason] = reasons.get(reason, 0) + 1
for k,v in sorted(reasons.items(), key=lambda x:-x[1]):
    print(f"    '{k}': {v}")
print()
# cross-check: do the stated reasons match the ACTUAL unsupported ops?
print("Reason-accuracy spot check (stated reason vs actual unsupported_ops):")
for _, r in gap[gap['abstained']].head(10).iterrows():
    m = re.search(r'"reason"\s*:\s*"([^"]+)"', str(r['response']))
    stated = m.group(1) if m else '?'
    actual = str(r['unsupported_ops'])
    match = any(s.strip() in actual for s in stated.lower().split())
    print(f"    QID {r['question_id']}: stated='{stated}' actual='{actual}' {'OK' if match else 'MISMATCH'}")
