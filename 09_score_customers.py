"""Deployment demo: score customers with the saved final model and assign a risk segment and a recommended action.
Input: a CSV in NAFBS public-use format (labeled). Output: CSV with CASEID, fraud-risk score, segment, recommended action.
usage: python src/09_score_customers.py <input.csv> <output.csv>   (defaults: the test rows of the NAFBS file -> outputs/scored_customers_demo.csv)
"""
import sys, os, warnings
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import load
from features import build
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'cfpb_nafbs-puf-labeled_2026-02.csv')
INP = sys.argv[1] if len(sys.argv) > 1 else None
OUTF = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'outputs', 'scored_customers_demo.csv')
art = joblib.load(os.path.join(ROOT, 'outputs', 'final_model.joblib'))
ACTIONS = {
    'Higher': 'Proactive scam education in app and by message; step-up confirmation for new P2P payees and first-time debit transfers; priority fraud-team review',
    'Moderate': 'Periodic scam-awareness messages; standard monitoring; offer alerts and trusted-contact setup',
    'Lower': 'Standard monitoring only; avoid extra friction; keep non-digital safeguards (phone-scam warnings, branch staff awareness)',
}
if INP:
    d = load(INP)
else:   # demo: the held-out test respondents, which the model never saw during training
    d = load(RAW); m = d.dropna(subset=['FRAUD_EXP']).reset_index(drop=True); y = m.FRAUD_EXP.astype(int).values
    _, ite = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=640); d = m.iloc[ite].copy()
d, BIN, CAT, NUM = build(d)
X = d[art['BIN'] + art['CAT'] + art['NUM']].copy()
for c in art['CAT']: X[c] = X[c].astype(object)
score = art['model'].predict_proba(X)[:, 1]; c1, c2 = art['cuts']
seg = np.where(score < c1, 'Lower', np.where(score < c2, 'Moderate', 'Higher'))
out = pd.DataFrame({'CASEID': d.CASEID.values, 'risk_score': score.round(3), 'segment': seg, 'recommended_action': [ACTIONS[s] for s in seg]})
out.to_csv(OUTF, index=False)
print(f'Scored {len(out)} customers -> {OUTF}'); print(out.segment.value_counts().to_string())
print(out.sort_values('risk_score', ascending=False).head(3).to_string(index=False))
