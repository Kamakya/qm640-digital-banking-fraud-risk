"""Final RQ4 model: L1 (lasso) logistic regression on the strict expanded feature set (S4).
Same 80/20 split and leakage-safe pipeline as 04/06. Reports discrimination, calibration, thresholds, fairness,
risk segments with profiles, and odds ratios; saves the fitted model for 09_score_customers.py.
usage: python src/08_final_model.py  (optional args: <raw.csv> <outdir>)
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve, confusion_matrix)
from sklearn.calibration import calibration_curve
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import load
from features import build
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'data', 'raw', 'cfpb_nafbs-puf-labeled_2026-02.csv')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'outputs'); os.makedirs(OUT, exist_ok=True)
SEED = 640
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
DARK, MID, LIGHT, ACC = '#1f3b5c', '#5b84b1', '#b9cde5', '#c0504d'

d, BIN, CAT, NUM = build(load(RAW))
m = d.dropna(subset=['FRAUD_EXP']).reset_index(drop=True); y = m.FRAUD_EXP.astype(int).values
X = m[BIN + CAT + NUM].copy()
for c in CAT: X[c] = X[c].astype(object)
itr, ite = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)   # identical split to 04/06
Xtr, Xte, ytr, yte = X.iloc[itr], X.iloc[ite], y[itr], y[ite]
pre = ColumnTransformer([('bin', SimpleImputer(strategy='most_frequent'), BIN),
                         ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('oh', OneHotEncoder(drop='first', handle_unknown='ignore'))]), CAT),
                         ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), NUM)])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
gs = GridSearchCV(Pipeline([('pre', pre), ('clf', LogisticRegression(max_iter=4000, solver='liblinear', penalty='l1'))]),
                  {'clf__C': [.01, .03, .1, .3, 1]}, scoring='roc_auc', cv=cv, n_jobs=-1).fit(Xtr, ytr)
model = gs.best_estimator_
p = model.predict_proba(Xte)[:, 1]; ptr = model.predict_proba(Xtr)[:, 1]
oof = cross_val_predict(model, Xtr, ytr, cv=cv, method='predict_proba')[:, 1]
rng = np.random.default_rng(SEED); BOOT = [rng.integers(0, len(yte), len(yte)) for _ in range(1000)]
ci = lambda fn, q: (float(np.percentile([fn(yte[b], q[b]) for b in BOOT], 2.5)), float(np.percentile([fn(yte[b], q[b]) for b in BOOT], 97.5)))

# ------------------------------------------------ discrimination and baseline
base = DummyClassifier(strategy='prior').fit(Xtr, ytr).predict_proba(Xte)[:, 1]
res = dict(n=len(y), n_train=len(ytr), n_test=len(yte), ev_train=int(ytr.sum()), ev_test=int(yte.sum()), prevalence=float(yte.mean()),
           features=len(BIN + CAT + NUM), parameters=int(model.named_steps['pre'].transform(Xtr[:5]).shape[1]),
           nonzero=int((model.named_steps['clf'].coef_[0] != 0).sum()), C=float(gs.best_params_['clf__C']),
           cv_auc=float(gs.best_score_), cv_auc_sd=float(gs.cv_results_['std_test_score'][gs.best_index_]),
           train_auc=float(roc_auc_score(ytr, ptr)), test_auc=float(roc_auc_score(yte, p)), auc_ci=ci(roc_auc_score, p),
           pr_auc=float(average_precision_score(yte, p)), train_pr_auc=float(average_precision_score(ytr, ptr)),
           brier=float(brier_score_loss(yte, p)), brier_base=float(brier_score_loss(yte, base)), base_auc=float(roc_auc_score(yte, base)))
# ------------------------------------------------ calibration (slope and intercept on the logit scale)
lp = np.log(p / (1 - p))
cal = sm.GLM(yte, sm.add_constant(lp), family=sm.families.Binomial()).fit()
citl = sm.GLM(yte, np.ones((len(yte), 1)), family=sm.families.Binomial(), offset=lp).fit()
res['cal_slope'] = float(cal.params[1]); res['cal_slope_ci'] = [float(x) for x in cal.conf_int()[1]]
res['cal_intercept'] = float(citl.params[0]); res['mean_pred'] = float(p.mean())
fp_, mp_ = calibration_curve(yte, p, n_bins=8, strategy='quantile')
# ------------------------------------------------ thresholds
pr, rc, th = precision_recall_curve(ytr, oof); f = 2 * pr * rc / np.maximum(pr + rc, 1e-9); THR = float(th[np.argmax(f[:-1])])
def at(t, mask=None):
    yy, pp = (yte, p) if mask is None else (yte[mask], p[mask]); yh = (pp >= t).astype(int)
    TP = int(((yh == 1) & (yy == 1)).sum()); FP = int(((yh == 1) & (yy == 0)).sum()); FN = int(((yh == 0) & (yy == 1)).sum()); TN = int(((yh == 0) & (yy == 0)).sum())
    prec = TP / (TP + FP) if TP + FP else float('nan'); rec = TP / (TP + FN) if TP + FN else float('nan')
    return dict(threshold=float(t), flagged=TP + FP, flagged_pct=(TP + FP) / len(yy), TP=TP, FP=FP, FN=FN, TN=TN, precision=prec, recall=rec,
                specificity=TN / (TN + FP) if TN + FP else float('nan'), f1=2 * prec * rec / (prec + rec) if TP else 0.0, accuracy=(TP + TN) / len(yy))
qt = np.quantile(oof, [.9, .8, 2 / 3])                     # top 10%, 20%, 33% cut points fixed on TRAINING out-of-fold scores
res['thresholds'] = [dict(rule='Max F1 (training)', **at(THR))] + [dict(rule=f'Top {k} of training scores', **at(float(t))) for k, t in zip(['10%', '20%', '33%'], qt)]
# ------------------------------------------------ segments (tertiles of training OOF scores) and profiles
c1, c2 = np.quantile(oof, [1 / 3, 2 / 3]); res['cuts'] = [float(c1), float(c2)]
seg = np.where(p < c1, 'Lower', np.where(p < c2, 'Moderate', 'Higher'))
te = m.iloc[ite].copy(); te['score'] = p; te['seg'] = seg; te['y'] = yte
prof = {}
for s_ in ['Lower', 'Moderate', 'Higher']:
    g = te[te.seg == s_]
    prof[s_] = dict(n=len(g), events=int(g.y.sum()), fraud_rate=float(g.y.mean()), lift=float(g.y.mean() / yte.mean()), mean_score=float(g.score.mean()),
                    share_of_victims=float(g.y.sum() / yte.sum()), aged_60_plus=float((g.AGE4 == '60+').mean()), mobile=float(g.MOBILE_USE.mean()),
                    p2p=float(g.P2P_USE.mean()), chat=float(g.CHAT_USE.mean()), atm=float(g.ATM_b.mean()), overdraft_never=float((g.OVER_c == 'Never').mean()),
                    renter=float((g.HOUSING_c == 'Rented for cash').mean()), income_u30k=float((g.INCOME4 == 'Less than $30,000').mean()),
                    bank_false_pos=float(g.FALSE_POS.mean()), money_lost_if_victim=float(g.FIN_LOSS.mean()) if g.FIN_LOSS.notna().any() else float('nan'))
res['segments'] = prof; res['seg_ratio'] = prof['Higher']['fraud_rate'] / prof['Lower']['fraud_rate']
# ------------------------------------------------ fairness by group
fair = {}
for lab, mk in [('Aged 60+', te.AGE4 == '60+'), ('Under 60', te.AGE4 != '60+'), ('Female', te.SEX == 'Female'), ('Male', te.SEX == 'Male'),
                ('White NH', te.RACE4 == 'White NH'), ('Black NH', te.RACE4 == 'Black NH'), ('Hispanic', te.RACE4 == 'Hispanic'), ('Other NH', te.RACE4 == 'Other NH')]:
    mk = mk.values
    if mk.sum() < 20 or yte[mk].sum() < 5: continue
    r = at(THR, mk)
    fair[lab] = dict(n=int(mk.sum()), events=int(yte[mk].sum()), auc=float(roc_auc_score(yte[mk], p[mk])), fraud_rate=float(yte[mk].mean()),
                     mean_score=float(p[mk].mean()), higher_seg=float((seg[mk] == 'Higher').mean()), recall=r['recall'], precision=r['precision'])
res['fairness'] = fair
# ------------------------------------------------ odds ratios of retained terms
names = model.named_steps['pre'].get_feature_names_out(); coef = model.named_steps['clf'].coef_[0]
nz = sorted([(n, float(c)) for n, c in zip(names, coef) if c != 0], key=lambda z: -abs(z[1]))
res['coefs'] = [(n.split('__', 1)[1], c, float(np.exp(c))) for n, c in nz]
res['intercept'] = float(model.named_steps['clf'].intercept_[0])
json.dump(res, open(os.path.join(OUT, 'final_model.json'), 'w'), indent=1, default=float)
joblib.dump(dict(model=model, BIN=BIN, CAT=CAT, NUM=NUM, cuts=[float(c1), float(c2)], threshold=THR), os.path.join(OUT, 'final_model.joblib'))
print(json.dumps({k: v for k, v in res.items() if k not in ('coefs', 'thresholds', 'segments', 'fairness')}, indent=1, default=float))
print(pd.DataFrame(res['thresholds']).round(3).to_string()); print(pd.DataFrame(prof).T.round(3).to_string()); print(pd.DataFrame(fair).T.round(3).to_string())
for n_, c_, o_ in res['coefs'][:20]: print(f'{n_:40s} {c_:+.3f}  OR {o_:.2f}')

# ------------------------------------------------ figures
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
axs[0].plot([0, .8], [0, .8], color='#999', ls=':', lw=1); axs[0].plot(mp_, fp_, marker='o', color=DARK, lw=1.6, ms=4)
axs[0].set_xlim(0, .8); axs[0].set_ylim(0, .8); axs[0].set_xlabel('Mean predicted probability'); axs[0].set_ylabel('Observed fraud rate')
axs[0].text(.03, .72, f"slope {res['cal_slope']:.2f}\nBrier {res['brier']:.3f}", fontsize=8.5); axs[0].set_title('A. Calibration (test set)', fontsize=10, loc='left')
ss = ['Lower', 'Moderate', 'Higher']; rt = [prof[s_]['fraud_rate'] * 100 for s_ in ss]
axs[1].bar(ss, rt, color=[LIGHT, MID, DARK], width=.6); axs[1].axhline(yte.mean() * 100, color='#555', ls='--', lw=.9)
axs[1].text(-.4, yte.mean() * 100 + 1.2, f'overall {yte.mean() * 100:.1f}%', fontsize=8, color='#555')
for i, s_ in enumerate(ss): axs[1].text(i, rt[i] + 1, f"{rt[i]:.1f}%\n(lift {prof[s_]['lift']:.2f})", ha='center', fontsize=8)
axs[1].set_ylim(0, max(rt) * 1.35); axs[1].set_ylabel('Observed fraud rate, test set'); axs[1].set_xlabel('Risk segment'); axs[1].set_title('B. Risk segments', fontsize=10, loc='left')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_final_model.png'), dpi=200); plt.close(fig)
top = res['coefs'][:14][::-1]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh([n for n, _, _ in top], [o for _, _, o in top], left=0, color=[DARK if o > 1 else LIGHT for _, _, o in top])
ax.axvline(1, color='#555', lw=.8, ls='--'); ax.set_xscale('log'); ax.set_xlabel('Odds ratio in the final model (log scale)'); ax.tick_params(axis='y', labelsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_final_coefs.png'), dpi=200); plt.close(fig)
