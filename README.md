# Digital Banking Fraud Risk and Customer Experience

QM640 Data Analytics Capstone, Walsh College.

This repository holds the data, documentation and code for a study of fraud exposure,
financial loss, false-positive fraud interventions and risk segmentation among U.S. bank
and credit union account holders.

## Research questions

| RQ | Question | Outcome | Method |
|---|---|---|---|
| RQ1 | Are mobile, online, P2P and automated-chat use associated with fraud experience, after controlling for customer characteristics? | `FRAUD_EXP` | Chi-square tests, logistic regression |
| RQ2 | Among fraud victims, are the fraud channel, scam type, bank detection and repeat victimization associated with money being taken? | `FIN_LOSS` | Chi-square / Fisher tests, logistic regression |
| RQ3 | Are digital-banking use and institution type associated with false-positive fraud interventions, after controlling for fraud experience? | `FALSE_POS` | Chi-square tests, logistic regression |
| RQ4 | Can machine-learning models predict fraud experience well enough to form risk segments? | `FRAUD_EXP` | Logistic regression, Random Forest, Gradient Boosting |

## Data

- Source: Consumer Financial Protection Bureau, National Age-Friendly Banking Survey (NAFBS) Public Use File.
- Fielded January 9 to February 9, 2024; 2,721 respondents; 284 variables.
- The labeled CSV is included in `data/raw/`. It is a public release by a U.S. federal agency and
  contains no personally identifying information. Official download links are in `docs/source_links.md`.
- The data dictionary for every variable used in the study is in `docs/data_dictionary.csv`.

## Repository structure

```
qm640-digital-banking-fraud-risk/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/cfpb_nafbs-puf-labeled_2026-02.csv
│   └── processed/nafbs_analysis.csv   analysis-ready file written by 03_cleaning_eda.py
├── docs/
│   ├── data_dictionary.csv
│   └── source_links.md
├── src/
│   ├── prep.py               derivation rules for all variables
│   ├── 01_sample_size.py     sample-size calculations (interim report Tables 3, A1 and A2)
│   ├── 02_descriptives.py    sample profile and outcome prevalence
│   ├── 03_cleaning_eda.py    cleaning log, EDA figures, processed data file (interim report)
│   ├── 04_models.py          RQ1-RQ3 logistic regressions, RQ4 classifiers and risk segments
│   ├── 05_sensitivity.py     RQ4 check without account alerts
│   ├── 06_rq4_features.py    RQ4 with expanded input variables (mentor feedback)
│   ├── 07_rq4_errors.py      RQ4 precision/recall trade-off and false positive / false negative examples
│   ├── features.py           shared feature rules for the final model (strict expanded set)
│   ├── 08_final_model.py     final RQ4 model: L1 logistic regression, calibration, fairness, risk segments
│   └── 09_score_customers.py deployment demo: scores customers into risk segments with recommended actions
├── notebooks/
│   └── QM640_Fraud_Risk_Analysis.ipynb   the full analysis, step by step, with outputs
└── outputs/                  result tables and figures
```

## Notebook

`notebooks/QM640_Fraud_Risk_Analysis.ipynb` runs the whole analysis in one place (setup, variable derivation,
data cleaning, sample size, EDA, RQ1-RQ3 regressions, RQ4 models, sensitivity check, mentor feedback on
RQ4, summary), with an explanation after each step. It gives the same results as the scripts below. Open it
in Jupyter or Google Colab and choose Run all (about 10 minutes); in Colab it downloads the data from this repository.

## How to run

Requires Python 3.11 or later.

```bash
git clone <this repository URL>
cd qm640-digital-banking-fraud-risk
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/00_build_database.py  # loads the CSV into data/nafbs.sqlite and verifies the load
python src/01_sample_size.py     # prints every sample-size input and result
python src/02_descriptives.py    # sample profile and outcome chart
python src/03_cleaning_eda.py    # cleaning log + EDA figures to outputs/, data/processed/nafbs_analysis.csv
python src/04_models.py          # model results (outputs/models.json) and figures, about 3 minutes
python src/05_sensitivity.py     # outputs/sensitivity.json
python src/06_rq4_features.py    # outputs/rq4_features.json, about 5 minutes
python src/07_rq4_errors.py      # outputs/rq4_errors.json, fig_pr_tradeoff.png, fig_score_overlap.png
python src/08_final_model.py     # outputs/final_model.json, final_model.joblib, fig_final_model.png
python src/09_score_customers.py # outputs/scored_customers_demo.csv (or: <input.csv> <output.csv>)
python src/10_tuning_importance.py   # grid-search detail and permutation importance (outputs/tuning_importance.json)
python src/11_train_test_evaluation.py  # training vs. test metrics, ROC curves, confusion matrix (fig_roc_cm.png)
python src/12_final_model_errors.py     # error analysis and example respondents of the final model (outputs/final_model_errors.json)
```

## Key derivation rules (`src/prep.py`)

| Variable | Rule |
|---|---|
| `FRAUD_EXP` | 1 if `FRAUD1` is one time or more, 0 if never; "I'm not sure" and skipped are missing |
| `FIN_LOSS` | 1 if `FRAUD2` reports money lost (recovered or not), 0 if no money was taken; fraud victims only |
| `UNREC_LOSS` | 1 if some or none of the loss was recovered, 0 otherwise; fraud victims only |
| `FALSE_POS` | 1 if `FRAUD8` is one time or more, 0 if never; skipped is missing |

Items about the fraud incident (`FRAUD2` to `FRAUD6`, `SCAM_*`) were asked only of fraud victims
and are used only in RQ2.

## Sample size

The final sample size is the largest minimum requirement across RQ1 to RQ4. Running
`src/01_sample_size.py` reproduces it and saves the detail to `outputs/sample_size_results.json`.

## Limitations

Survey data are self-reported and cross-sectional. Results are associations and predictive accuracy,
not causal effects, and the RQ4 model describes customer risk profiles, not a fraud detection system.
