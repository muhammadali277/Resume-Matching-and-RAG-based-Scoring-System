# src/parse_and_chunk.py
import os, pickle
import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize
from pathlib import Path
nltk.download('punkt_tab')

ROOT = Path(__file__).resolve().parents[1]
MERGED_CSV = ROOT / "data" / "resume_score_merged.csv"
OUT_DIR = ROOT / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAPPINGS_PATH = OUT_DIR / "mappings.pkl"

# automatic field detection
df = pd.read_csv(MERGED_CSV)

# find resume text and optional job_description and score
resume_col = None
job_col = None
score_col = None
for c in df.columns:
    cl = c.lower()
    if 'resume' in cl or 'cv' in cl or 'candidate' in cl:
        resume_col = c
    if 'job' in cl or 'jd' in cl or 'vacancy' in cl:
        job_col = c
    if 'score' in cl or 'match' in cl:
        score_col = c

if resume_col is None:
    # fallback: pick longest-text column
    text_lengths = {c: df[c].astype(str).str.len().median() for c in df.columns}
    resume_col = max(text_lengths, key=text_lengths.get)
    print("Fallback picked resume_col:", resume_col)

print("Using resume column:", resume_col)
if job_col:
    print("Found job description column:", job_col)
if score_col:
    print("Found score column:", score_col)

def chunk_text(text, max_chars=300):
    if not isinstance(text, str):
        return []
    sents = sent_tokenize(text)
    chunks = []
    cur = ""
    for s in sents:
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    if not chunks and text:
        for i in range(0, len(text), max_chars):
            chunks.append(text[i:i+max_chars])
    return chunks

chunk_texts, resume_ids, rows_meta = [], [], []
for idx, row in df.iterrows():
    text = row.get(resume_col, "")
    chunks = chunk_text(text, max_chars=300)
    if not chunks:
        continue
    for c in chunks:
        chunk_texts.append(c)
        resume_ids.append(int(idx))
    rows_meta.append({
        'idx': int(idx),
        'resume_text': text,
        'job_text': row.get(job_col, "") if job_col else "",
        'score': row.get(score_col, None) if score_col else None
    })

mappings = {
    'chunk_texts': chunk_texts,
    'resume_ids': resume_ids,
    'rows_meta': rows_meta,
    'resume_col': resume_col,
    'job_col': job_col,
    'score_col': score_col
}

with open(MAPPINGS_PATH, 'wb') as f:
    pickle.dump(mappings, f)

print("Saved mappings:", MAPPINGS_PATH)
print("Chunks:", len(chunk_texts), "Resume entries:", len(rows_meta))
