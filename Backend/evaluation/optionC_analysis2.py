import pandas as pd, re

d = pd.read_csv('optionC_abstention_run.csv')
# run file already has 'expressible' and 'n_tables'; only bring in unsupported_ops
extra = pd.read_csv('Test Files/expressibility.csv')[['question_id','unsupported_ops']]
d = d.merge(extra, on='question_id', how='left')

d['abstained'] = d['response'].apply(lambda r: 'infeasible' in str(r).lower())

gap = d[d['expressible']==False]      # SHOULD abstain
feas = d[d['expressible']==True]      # should NOT abstain

print("="*66)
print("OPTION C — EXPLICIT ABSTENTION (ABSTENTION=1), n=%d" % len(d))
print("="*66)
print("\nTHE 2x2 (discrimination test):")
print(f"  {'':30}{'abstained':>11}{'proceeded':>11}")
print(f"  {'infeasible (n=%d)  SHOULD'%len(gap):30}{int(gap['abstained'].sum()):>11}{int((~gap['abstained']).sum()):>11}")
print(f"  {'feasible   (n=%d)  SHOULD NOT'%len(feas):30}{int(feas['abstained'].sum()):>11}{int((~feas['abstained']).sum()):>11}")
print("\nRATES:")
print(f"  Abstention on INFEASIBLE (want HIGH): {gap['abstained'].mean():.3f}  ({int(gap['abstained'].sum())}/{len(gap)})")
print(f"  False-abstention on FEASIBLE (want LOW): {feas['abstained'].mean():.3f}  ({int(feas['abstained'].sum())}/{len(feas)})")
correct = int(gap['abstained'].sum() + (~feas['abstained']).sum())
print(f"  Correct decisions overall: {correct}/{len(d)} = {correct/len(d):.3f}")

print("\nREASONS on abstained-infeasible (parroting check):")
reasons = {}
for _, r in gap[gap['abstained']].iterrows():
    m = re.search(r'"reason"\s*:\s*"([^"]+)"', str(r['response']))
    k = (m.group(1) if m else '?').lower().strip()
    reasons[k] = reasons.get(k,0)+1
for k,v in sorted(reasons.items(), key=lambda x:-x[1]):
    print(f"    '{k}': {v}")

print("\nReason-accuracy (stated vs actual unsupported_ops), first 12 abstained:")
ok=0; tot=0
for _, r in gap[gap['abstained']].iterrows():
    m = re.search(r'"reason"\s*:\s*"([^"]+)"', str(r['response']))
    stated = (m.group(1) if m else '?').lower()
    actual = str(r['unsupported_ops']).lower()
    match = any(s.strip() in actual for s in re.split(r'[ ,]+', stated) if s.strip())
    tot+=1; ok+=int(match)
    if tot<=12:
        print(f"    QID {r['question_id']}: stated='{stated}' | actual='{actual}' | {'OK' if match else 'MISMATCH'}")
print(f"  reason-accuracy: {ok}/{tot} = {ok/tot:.3f}" if tot else "  none abstained")

# what did it do on the infeasible ones it did NOT abstain on?
print("\nOn infeasible queries where it did NOT abstain — what happened?")
na = gap[~gap['abstained']]
if len(na):
    for _, r in na.head(8).iterrows():
        print(f"    QID {r['question_id']}: {str(r['response'])[:90]}")
else:
    print("    (none — it abstained on ALL infeasible queries)")
