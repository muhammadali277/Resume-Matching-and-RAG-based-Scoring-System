# src/download_and_merge.py
import json, glob, os, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLONE_FOLDER = ROOT / "Resume-Score-Details"    # adjust if you cloned elsewhere
if not CLONE_FOLDER.exists():
    # try alternative common path
    CLONE_FOLDER = ROOT.parent / "Resume-Score-Details" / "data"

DATA_FILES_GLOB = str(CLONE_FOLDER / "data" / "*.json") if (CLONE_FOLDER / "data").exists() else str(CLONE_FOLDER / "*.json")
OUT_DIR = ROOT / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "resume_score_merged.csv"

def load_all_jsons(glob_pattern):
    files = glob.glob(glob_pattern)
    if not files:
        raise FileNotFoundError(f"No json files found with pattern: {glob_pattern}. Check clone path.")
    rows = []
    for f in files:
        try:
            with open(f, 'r', encoding='utf8') as fh:
                j = json.load(fh)
                rows.append(j)
        except Exception as e:
            print("Skipping", f, "error:", e)
    return rows

def unify_rows(rows):
    # convert list[dict] to DataFrame, flatten nested dicts lightly
    df = pd.json_normalize(rows)
    return df

if __name__ == "__main__":
    print("Loading JSON files...")
    rows = load_all_jsons(DATA_FILES_GLOB)
    print(f"Loaded {len(rows)} JSON files.")
    df = unify_rows(rows)
    print("Columns detected:", df.columns.tolist())
    # Try to identify common fields
    candidate_resume_cols = [c for c in df.columns if 'resume' in c.lower()]
    candidate_job_cols = [c for c in df.columns if 'job' in c.lower() or 'vacancy' in c.lower() or 'jd' in c.lower()]
    print("Potential resume columns:", candidate_resume_cols)
    print("Potential job columns:", candidate_job_cols)
    # Save merged CSV
    df.to_csv(OUT_CSV, index=False)
    print("Saved merged CSV to", OUT_CSV)
    print("You can open it and inspect column names. Typical fields: resume_text, job_description, score")
