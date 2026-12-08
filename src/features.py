"""Feature construction for the final RQ4 model (strict expanded set S4), shared by 08_final_model.py and
09_score_customers.py so that training and scoring use identical rules. Same definitions as 06_rq4_features.py."""
import numpy as np, pandas as pd

SPECIAL = ['SKIPPED ON WEB', "DON'T KNOW", 'REFUSED', "I'm not sure", 'Unknown', "I don't know", 'I don’t know', 'I don’t know.',
           "Don't know", 'Prefer not to say', '98', '']
SHOCKS = {1: 'widowed', 2: 'moved', 3: 'disaster_loss', 8: 'became_caregiver', 9: 'fully_retired', 10: 'part_retired', 11: 'reduced_hours'}

def _clean(s):
    s = s.astype(str).str.strip(); return s.where(~s.isin(SPECIAL + ['nan']))

def build(d):
    """d = output of prep.load(). Adds the strict expanded features and returns (d, BIN, CAT, NUM)."""
    yn = lambda c: _clean(d[c]).map({'Yes': 1.0, 'No': 0.0})
    d['TYPE3'] = d.TYPE.where(d.TYPE.isin(['Bank', 'Credit Union', 'Online-only bank']))
    d['COMPUTER_VF'] = np.where(d.DEVICE1.isna() | (d.DEVICE1 == 'SKIPPED ON WEB'), np.nan, (d.DEVICE1 == 'Very frequently').astype(float))
    d['PHONE_VF'] = np.where(d.DEVICE2.isna() | (d.DEVICE2 == 'SKIPPED ON WEB'), np.nan, (d.DEVICE2 == 'Very frequently').astype(float))
    for c in ['AGE7', 'INCOME9', 'EDUC5', 'MARITAL', 'EMPLOY', 'HHSIZE', 'HOUSING', 'REGION4', 'PHONESERVICE', 'LENGTH', 'OVER', 'DEVICE3', 'SKILL']:
        d[c + '_c'] = _clean(d[c])
    for c in ['CHILDREN', 'LANGOTHR', 'VETERAN', 'BIGBANK', 'ATM', 'BRANCH', 'WIN', 'HELP', 'CG', 'CONT', 'POA1', 'CONT3']: d[c + '_b'] = yn(c)
    d['METRO_b'] = (d.METRO == 'Metro Area').astype(float); d['INTERNET_b'] = (d.INTERNET == 'Internet Household').astype(float)
    for i in [1, 2, 3, 4]: d[f'ACC2_{i}_b'] = yn(f'ACC2_{i}')      # paper statements, larger font, ATM video teller, passenger-side ATM
    for i in [3, 4, 6]: d[f'FEAT1_{i}_b'] = yn(f'FEAT1_{i}')      # bill-pay reminders, online/automatic bill pay, overdraft protection
    for i in range(1, 7): d[f'ASSET_{i}_b'] = yn(f'ASSETS_{i}')
    for i in range(1, 6): d[f'DEBT_{i}_b'] = yn(f'DEBT2_{i}')
    d['ASSETS_n'] = pd.to_numeric(d.ASSETS_COUNT, errors='coerce'); d['DEBT_n'] = pd.to_numeric(d.DEBT2_COUNT, errors='coerce')
    for i, nm in SHOCKS.items(): d[f'SHOCK_{nm}_b'] = yn(f'SHOCK1_{i}')
    BIN = ['MOBILE_USE', 'WEB_USE', 'P2P_USE', 'CHAT_USE', 'COMPUTER_VF', 'PHONE_VF', 'CHILDREN_b', 'LANGOTHR_b', 'VETERAN_b', 'METRO_b', 'INTERNET_b',
           'BIGBANK_b', 'ATM_b', 'BRANCH_b', 'WIN_b', 'ACC2_1_b', 'ACC2_2_b', 'ACC2_3_b', 'ACC2_4_b', 'FEAT1_3_b', 'FEAT1_4_b', 'FEAT1_6_b'] + \
          [f'ASSET_{i}_b' for i in range(1, 7)] + [f'DEBT_{i}_b' for i in range(1, 6)] + ['HELP_b', 'CG_b', 'CONT_b', 'POA1_b', 'CONT3_b'] + \
          [f'SHOCK_{nm}_b' for nm in SHOCKS.values()]
    CAT = ['TYPE3', 'AGE4', 'SEX', 'RACE4', 'EDUC4', 'INCOME4', 'URBAN3', 'AGE7_c', 'INCOME9_c', 'EDUC5_c', 'MARITAL_c', 'EMPLOY_c', 'HHSIZE_c',
           'HOUSING_c', 'REGION4_c', 'PHONESERVICE_c', 'LENGTH_c', 'OVER_c', 'DEVICE3_c', 'SKILL_c']
    NUM = ['ASSETS_n', 'DEBT_n']
    return d, BIN, CAT, NUM
