"""RQ4 final model: hyperparameter grid-search detail and feature importance.
Re-runs the same GridSearchCV as 08_final_model.py (L1 logistic, C grid, 5-fold stratified CV, ROC-AUC, seed 640)
and reports, for every C, the CV AUC and how many inputs the lasso keeps. Then computes permutation importance of
each of the 67 original inputs on the held-out test set (drop in test ROC-AUC when that input is shuffled, 30 repeats).
usage: python src/10_tuning_importance.py   -> outputs/tuning_importance.json
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import load
from features import build
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'cfpb_nafbs-puf-labeled_2026-02.csv')
SEED = 640

d, BIN, CAT, NUM = build(load(RAW))
m = d.dropna(subset=['FRAUD_EXP']).reset_index(drop=True); y = m.FRAUD_EXP.astype(int).values
X = m[BIN + CAT + NUM].copy()
for c in CAT: X[c] = X[c].astype(object)
itr, ite = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
Xtr, Xte, ytr, yte = X.iloc[itr], X.iloc[ite], y[itr], y[ite]
pre = ColumnTransformer([('bin', SimpleImputer(strategy='most_frequent'), BIN),
                         ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('oh', OneHotEncoder(drop='first', handle_unknown='ignore'))]), CAT),
                         ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), NUM)])
pipe = Pipeline([('pre', pre), ('clf', LogisticRegression(max_iter=4000, solver='liblinear', penalty='l1'))])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
GRID = [.01, .03, .1, .3, 1]
gs = GridSearchCV(pipe, {'clf__C': GRID}, scoring='roc_auc', cv=cv, n_jobs=-1, return_train_score=True).fit(Xtr, ytr)

grid = []
for i, C in enumerate(GRID):
    fit = pipe.set_params(clf__C=C).fit(Xtr, ytr)
    grid.append(dict(C=C, cv_auc=float(gs.cv_results_['mean_test_score'][i]), cv_sd=float(gs.cv_results_['std_test_score'][i]),
                     train_auc=float(gs.cv_results_['mean_train_score'][i]), nonzero=int((fit.named_steps['clf'].coef_[0] != 0).sum()),
                     test_auc=float(roc_auc_score(yte, fit.predict_proba(Xte)[:, 1]))))
best = gs.best_estimator_
pi = permutation_importance(best, Xte, yte, scoring='roc_auc', n_repeats=30, random_state=SEED, n_jobs=-1)
imp = sorted([dict(feature=f, mean=float(a), sd=float(s)) for f, a, s in zip(X.columns, pi.importances_mean, pi.importances_std)],
             key=lambda r: -r['mean'])
res = dict(best_C=float(gs.best_params_['clf__C']), grid=grid, perm_importance=imp)
json.dump(res, open(os.path.join(ROOT, 'outputs', 'tuning_importance.json'), 'w'), indent=1)
for g in grid: print(g)
for r in imp[:15]: print(r)
