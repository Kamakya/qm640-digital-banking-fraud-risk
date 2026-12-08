"""Training versus test evaluation of every RQ4 model, ROC curves, and the final model's confusion matrix.
Uses the same stratified 80/20 split (seed 640), the tuned hyperparameters from 04_models.py, and the saved final
model from 08_final_model.py. Each model's classification threshold is the F1-maximizing threshold on out-of-fold
training predictions, so the test set is used only for evaluation.
usage: python src/11_train_test_evaluation.py   -> outputs/train_test_metrics.json, outputs/fig_roc_cm.png
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, roc_curve,
                             precision_recall_curve, confusion_matrix)
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import load
from features import build
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'cfpb_nafbs-puf-labeled_2026-02.csv')
OUT = os.path.join(ROOT, 'outputs')
SEED = 640
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return float(th[np.argmax(f[:-1])])


def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    return dict(auc=float(roc_auc_score(y, p)), accuracy=float(accuracy_score(y, yh)), precision=float(precision_score(y, yh, zero_division=0)),
                recall=float(recall_score(y, yh)), f1=float(f1_score(y, yh, zero_division=0)))


# ---------------------------------------------------------------- original 14-feature models (same set-up as 04_models.py)
d = load(RAW)
FE_BIN = ['MOBILE_USE', 'WEB_USE', 'P2P_USE', 'CHAT_USE', 'ALERT_USE']
d['TYPE3'] = d.TYPE.where(d.TYPE.isin(['Bank', 'Credit Union', 'Online-only bank']))
d['COMPUTER_VF'] = np.where(d.DEVICE1.isin(['SKIPPED ON WEB']) | d.DEVICE1.isna(), np.nan, (d.DEVICE1 == 'Very frequently').astype(float))
d['PHONE_VF'] = np.where(d.DEVICE2.isin(['SKIPPED ON WEB']) | d.DEVICE2.isna(), np.nan, (d.DEVICE2 == 'Very frequently').astype(float))
FE_BIN += ['COMPUTER_VF', 'PHONE_VF']
FE_CAT = ['TYPE3', 'AGE4', 'SEX', 'RACE4', 'EDUC4', 'INCOME4', 'URBAN3']
m4 = d.dropna(subset=['FRAUD_EXP']).reset_index(drop=True)
X = m4[FE_BIN + FE_CAT].copy(); y = m4.FRAUD_EXP.astype(int).values
for c in FE_CAT: X[c] = X[c].astype(object)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
pre = ColumnTransformer([('bin', SimpleImputer(strategy='most_frequent'), FE_BIN),
                         ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('oh', OneHotEncoder(drop='first', handle_unknown='ignore'))]), FE_CAT)])
models = {  # tuned settings reported by 04_models.py
    'Baseline (majority class)': DummyClassifier(strategy='prior'),   # no-skill prevalence baseline: predicts the training fraud rate for everyone
    'Logistic regression (L2)': LogisticRegression(max_iter=2000, solver='liblinear', C=3),
    'Random Forest': RandomForestClassifier(n_estimators=400, max_depth=3, min_samples_leaf=50, max_features='sqrt', random_state=SEED, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=.03, max_depth=3, subsample=.8, random_state=SEED),
}
res, roc = {}, {}
for name, clf in models.items():
    pipe = Pipeline([('pre', pre), ('clf', clf)]).fit(Xtr, ytr)
    oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method='predict_proba')[:, 1]
    thr = float(ytr.mean()) if name.startswith('Baseline') else f1_threshold(ytr, oof)
    ptr, pte = pipe.predict_proba(Xtr)[:, 1], pipe.predict_proba(Xte)[:, 1]
    res[name] = dict(features='S0 (14)', threshold=thr, train=metrics(ytr, ptr, thr), test=metrics(yte, pte, thr))
    roc[name] = roc_curve(yte, pte)[:2]

# ---------------------------------------------------------------- final L1 model (saved by 08_final_model.py)
art = joblib.load(os.path.join(OUT, 'final_model.joblib'))
d2, BIN, CAT, NUM = build(load(RAW))
m = d2.dropna(subset=['FRAUD_EXP']).reset_index(drop=True); y2 = m.FRAUD_EXP.astype(int).values
X2 = m[BIN + CAT + NUM].copy()
for c in CAT: X2[c] = X2[c].astype(object)
itr, ite = train_test_split(np.arange(len(y2)), test_size=.2, stratify=y2, random_state=SEED)
model, thr = art['model'], art['threshold']
ptr, pte = model.predict_proba(X2.iloc[itr])[:, 1], model.predict_proba(X2.iloc[ite])[:, 1]
FN = 'Logistic regression (L1), final'
res[FN] = dict(features='S4 (67; 33 terms kept)', threshold=float(thr), train=metrics(y2[itr], ptr, thr), test=metrics(y2[ite], pte, thr))
roc[FN] = roc_curve(y2[ite], pte)[:2]
cm = confusion_matrix(y2[ite], (pte >= thr).astype(int), labels=[1, 0])          # rows: actual victim, nonvictim
cm_seg = confusion_matrix(y2[ite], (pte >= art['cuts'][1]).astype(int), labels=[1, 0])
res['_final_confusion'] = dict(threshold=float(thr), matrix=cm.tolist(), higher_segment_cut=float(art['cuts'][1]), matrix_higher_segment=cm_seg.tolist())
json.dump(res, open(os.path.join(OUT, 'train_test_metrics.json'), 'w'), indent=1)
for k, v in res.items():
    if not k.startswith('_'):
        print(f"{k:34s} thr={v['threshold']:.3f} | train " + ' '.join(f"{a}={b:.3f}" for a, b in v['train'].items()) + ' | test ' + ' '.join(f"{a}={b:.3f}" for a, b in v['test'].items()))
print(res['_final_confusion'])

# ---------------------------------------------------------------- figure: ROC curves (A) and confusion matrix (B)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
sty = {'Baseline (majority class)': ('#9a9a9a', ':', 1.4), 'Logistic regression (L2)': ('#5b84b1', '-', 1.6), 'Random Forest': ('#8fb8de', '--', 1.6),
       'Gradient Boosting': ('#b9a0d0', '-.', 1.6), FN: ('#c0504d', '-', 2.8)}
for k, (fpr, tpr) in roc.items():
    c, ls, lw = sty[k]
    a1.plot(fpr, tpr, color=c, ls=ls, lw=lw, label=f"{k.replace(', final', ' (final)').replace('Baseline (majority class)', 'No-skill prevalence baseline')}: AUC {res[k]['test']['auc']:.3f}")
a1.plot([0, 1], [0, 1], color='#cccccc', lw=.8)
a1.set_xlabel('False positive rate (1 − specificity)'); a1.set_ylabel('True positive rate (recall)')
a1.set_title('A. ROC curves on the test set (n = 506)', loc='left', fontsize=11, fontweight='bold')
a1.legend(loc='lower right', fontsize=8.6, frameon=False)
lab = np.array([['TP', 'FN'], ['FP', 'TN']])
a2.imshow(cm, cmap='Blues', vmin=0, vmax=cm.max() * 1.15)
for i in range(2):
    for j in range(2):
        a2.text(j, i, f"{lab[i, j]}\n{cm[i, j]}", ha='center', va='center', fontsize=13, fontweight='bold', color='white' if cm[i, j] > cm.max() * .6 else '#1a1a1a')
a2.set_xticks([0, 1], ['Flagged', 'Not flagged']); a2.set_yticks([0, 1], ['Victim', 'Nonvictim'])
a2.set_xlabel('Predicted (threshold %.3f)' % thr); a2.set_ylabel('Actual')
for s in a2.spines.values(): s.set_visible(False)
a2.set_title('B. Final model confusion matrix (test set)', loc='left', fontsize=11, fontweight='bold')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_roc_cm.png'), dpi=220); plt.close(fig)
