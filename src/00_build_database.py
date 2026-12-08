"""Database set-up and data access.
Loads the CFPB NAFBS labeled public use file (CSV) into a local SQLite database (data/nafbs.sqlite),
adds a primary key on CASEID, records load metadata, and verifies the load against the source file.
Downstream scripts can read the same records with SQL (see read_sql() below) or from the CSV.
usage: python src/00_build_database.py
"""
import os, sqlite3, hashlib, json, datetime
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, 'data', 'raw', 'cfpb_nafbs-puf-labeled_2026-02.csv')
DB = os.path.join(ROOT, 'data', 'nafbs.sqlite')
SRC_URL = 'https://www.consumerfinance.gov/data-research/national-age-friendly-banking-survey-data/'


def read_sql(query, db=DB):
    """Data access helper: run a read-only SQL query and return a DataFrame."""
    with sqlite3.connect(db) as con:
        return pd.read_sql_query(query, con)


if __name__ == '__main__':
    raw = pd.read_csv(CSV, dtype=str, keep_default_na=False)          # keep every survey label exactly as published
    sha = hashlib.sha256(open(CSV, 'rb').read()).hexdigest()
    if os.path.exists(DB):
        os.remove(DB)
    with sqlite3.connect(DB) as con:
        cols = ', '.join(f'"{c}" TEXT' + (' PRIMARY KEY' if c == 'CASEID' else '') for c in raw.columns)
        con.execute(f'CREATE TABLE puf_raw ({cols})')
        con.executemany(f'INSERT INTO puf_raw VALUES ({", ".join("?" * raw.shape[1])})', raw.itertuples(index=False, name=None))
        con.execute('CREATE TABLE load_log (source_file TEXT, source_url TEXT, sha256 TEXT, rows INTEGER, columns INTEGER, loaded_at TEXT)')
        con.execute('INSERT INTO load_log VALUES (?, ?, ?, ?, ?, ?)',
                    (os.path.basename(CSV), SRC_URL, sha, raw.shape[0], raw.shape[1], datetime.datetime.now().isoformat(timespec='seconds')))
        # analysis view: the items used for the three study outcomes
        con.execute('CREATE VIEW v_outcomes AS SELECT CASEID, FRAUD1, FRAUD2, FRAUD8, WEIGHT_FINAL FROM puf_raw')
    # verification: row count, column count, unique key, and identical content to the CSV
    back = read_sql('SELECT * FROM puf_raw')
    check = dict(rows=int(back.shape[0]), columns=int(back.shape[1]), unique_caseid=bool(back.CASEID.is_unique),
                 identical_to_csv=bool(back.sort_values('CASEID').reset_index(drop=True).equals(raw.sort_values('CASEID').reset_index(drop=True))),
                 sha256=sha, fraud1_counts=read_sql('SELECT FRAUD1, COUNT(*) AS n FROM v_outcomes GROUP BY FRAUD1 ORDER BY n DESC').values.tolist())
    json.dump(check, open(os.path.join(ROOT, 'outputs', 'database_check.json'), 'w'), indent=1)
    print(json.dumps(check, indent=1))
