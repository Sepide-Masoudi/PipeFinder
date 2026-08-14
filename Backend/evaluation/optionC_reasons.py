import pandas as pd, re

d = pd.read_csv('optionC_abstention_run.csv')
extra = pd.read_csv('Test Files/expressibility.csv')[['question_id','unsupported_ops']]
d = d.merge(extra, on='question_id', how='left')
d['abstained'] = d['response'].apply(lambda r: 'infeasible' in str(r).lower())
gap = d[d['expressible']==False]

# normalize word forms: map stated reason words to canonical op stems
def stem(w):
    w = w.lower().strip()
    for a,b in [('subtraction','subtract'),('subtracting','subtract'),
                ('division','divide'),('dividing','divide'),('divided','divide'),
                ('multiplication','multiply'),('multiplying','multiply'),
                ('subqueries','subquery'),('percentages','percentage')]:
        w = w.replace(a,b)
    return w

def reason_matches(stated, actual):
    stated_stem = stem(stated)
    actual = actual.lower()
    # percentage/ratio implies divide or multiply — count as related-correct
    words = re.split(r'[ ,]+', stated_stem)
    for w in words:
        w=w.strip()
        if not w: continue
        if w in actual: return True
        # percentage is computed via divide/multiply/subtract — treat as related
        if w=='percentage' and any(x in actual for x in ['divide','multiply','subtract']): return True
        if w=='ratio' and any(x in actual for x in ['divide','multiply']): return True
    return False

ab = gap[gap['abstained']]
ok=exact=related=0
rows=[]
for _, r in ab.iterrows():
    m = re.search(r'"reason"\s*:\s*"([^"]+)"', str(r['response']))
    stated = m.group(1) if m else '?'
    actual = str(r['unsupported_ops'])
    match = reason_matches(stated, actual)
    ok += int(match)
    rows.append((r['question_id'], stated, actual, match))

print("REASON ACCURACY (with word-form normalization):")
print(f"  correct: {ok}/{len(ab)} = {ok/len(ab):.3f}")
print()
print("  breakdown:")
for qid, stated, actual, match in rows:
    print(f"    QID {qid}: '{stated}' vs '{actual}' {'✓' if match else '✗'}")
