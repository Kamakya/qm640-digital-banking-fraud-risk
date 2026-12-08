"""Error analysis of the FINAL model (L1 logistic regression, S4 inputs): profiles of true/false positives and
negatives on the test set at the F1-optimal training threshold, and real example respondents from each cell.
Same split (seed 640) and threshold as 08_final_model.py.
usage: python src/12_final_model_errors.py   -> outputs/final_model_errors.json
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import load
from features import build
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'cfpb_nafbs-puf-labeled_2026-02.csv')
OUT = os.path.join(ROOT, 'outputs')
art = joblib.load(os.path.join(OUT, 'final_model.joblib'))
d, BIN, CAT, NUM = build(load(RAW))
m = d.dropna(subset=['FRAUD_EXP']).reset_index(drop=True); y = m.FRAUD_EXP.astype(int).values
X = m[BIN + CAT + NUM].copy()
for c in CAT: X[c] = X[c].astype(object)
itr, ite = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=640)
THR = art['threshold']
te = m.iloc[ite].copy(); te['score'] = art['model'].predict_proba(X.iloc[ite])[:, 1]; te['y'] = y[ite]; te['pred'] = (te.score >= THR).astype(int)
te['group'] = np.select([(te.y == 1) & (te.pred == 1), (te.y == 0) & (te.pred == 1), (te.y == 1) & (te.pred == 0), (te.y == 0) & (te.pred == 0)],
                        ['TP: fraud, flagged', 'FP: no fraud, flagged', 'FN: fraud, missed', 'TN: no fraud, not flagged'], default='')
prof = te.groupby('group').agg(n=('y', 'size'), mean_score=('score', 'mean'), aged_60_plus=('AGE4', lambda s: (s == '60+').mean()),
    mobile=('MOBILE_USE', 'mean'), p2p=('P2P_USE', 'mean'), chat=('CHAT_USE', 'mean'), alerts=('ALERT_USE', 'mean'),
    income_u30k=('INCOME4', lambda s: (s == 'Less than $30,000').mean()), bank_false_pos=('FALSE_POS', 'mean'))
order = ['TP: fraud, flagged', 'FN: fraud, missed', 'FP: no fraud, flagged', 'TN: no fraud, not flagged']
prof = prof.loc[order]
show = ['CASEID', 'AGE4', 'SEX', 'INCOME4', 'MOBILE_USE', 'P2P_USE', 'CHAT_USE', 'ALERT_USE', 'score', 'y']
ex = []
for g, asc in [('TP: fraud, flagged', False), ('FP: no fraud, flagged', False), ('FN: fraud, missed', True), ('TN: no fraud, not flagged', True)]:
    for _, r in te[te.group == g].sort_values('score', ascending=asc).head(3).iterrows():
        ex.append(dict(group=g, **{k: (float(r[k]) if isinstance(r[k], (np.floating, float)) else (int(r[k]) if isinstance(r[k], (np.integer,)) else r[k])) for k in show}))
res = dict(threshold=float(THR), profile=prof.round(4).reset_index().to_dict(orient='records'), examples=ex)
json.dump(res, open(os.path.join(OUT, 'final_model_errors.json'), 'w'), indent=1, default=float)
print(prof.round(3).to_string()); print(pd.DataFrame(ex).to_string(index=False))
