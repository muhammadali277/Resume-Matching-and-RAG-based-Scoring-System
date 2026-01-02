# src/rag_match.py
import os
import pickle
import numpy as np
from pathlib import Path
import faiss

# -----------------------
# Set Hugging Face cache paths (Windows safe)
# -----------------------
os.environ["HF_HOME"] = r"D:\nlp\hf_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\nlp\hf_cache\models"
os.environ["HF_DATASETS_CACHE"] = r"D:\nlp\hf_cache\datasets"
os.environ["HF_METRICS_CACHE"] = r"D:\nlp\hf_cache\metrics"

# -----------------------
# Imports after setting HF cache
# -----------------------
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# -----------------------
# Paths
# -----------------------
ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MAPPINGS_PATH = MODELS_DIR / "mappings.pkl"
FAISS_PATH = MODELS_DIR / "faiss_index.bin"

MODEL_NAME = os.getenv('MODEL_NAME', "all-mpnet-base-v2")
TOP_K = int(os.getenv('TOP_K', 5))
LLM_PROVIDER = 'local'  # force local

# -----------------------
# Load FAISS index and mappings
# -----------------------
print("Loading FAISS index...")
index = faiss.read_index(str(FAISS_PATH))

print("Loading mappings...")
with open(MAPPINGS_PATH, "rb") as f:
    mappings = pickle.load(f)

chunk_texts = mappings['chunk_texts']
resume_ids = mappings['resume_ids']
rows_meta = mappings.get('rows_meta', [])

# -----------------------
# Load embedding model
# -----------------------
print(f"Loading embedder: {MODEL_NAME}")
embedder = SentenceTransformer(MODEL_NAME)

# -----------------------
# Setup local generator
# -----------------------
print("Using local text generation model...")
generator = pipeline(
    "text2text-generation",
    model="t5-small",  # change to flan-t5-small if needed google/flan-t5-base
    device=-1,
    max_length=256
)

# -----------------------
# Retrieve top chunks
# -----------------------
def retrieve_top_chunks(jd_text, k=50):
    qv = embedder.encode([jd_text])
    qv = np.array(qv).astype('float32')
    qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
    scores, idx = index.search(qv, k)
    rows = []
    for s, i in zip(scores[0].tolist(), idx[0].tolist()):
        rows.append({'score': float(s), 'chunk': chunk_texts[i], 'resume_id': resume_ids[i]})
    return rows

# -------------------------------
# Build prompt (truncated chunks)
# -------------------------------
def build_prompt(jd, chunks, resume_id, max_chunks=2):
    chunks = chunks[:max_chunks]
    chunks_str = "\n\n".join([f"- {c['chunk']}" for c in chunks])
    prompt = f"""
You are an expert recruiter assistant. Use ONLY the evidence below to judge match quality—do not invent facts.

Job Description:
{jd}

Candidate Evidence (resume id {resume_id}):
{chunks_str}

Tasks:
1) Provide numeric match score 0-100 (higher is better).
2) Return top matching skills or experiences as bullets.
3) Return missing or weak skills as bullets.
4) Provide a short 3-line explanation referencing evidence.

Return a JSON object like this: {{ "score":<int>, "matches":[...], "missing":[...], "explanation":"..." }}
"""
    return prompt

# -----------------------
# Call local LLM safely
# -----------------------
def call_llm(prompt):
    out = generator(prompt, max_length=256)[0]['generated_text']
    return out

# -------------------------------
# Robust JSON parsing
# -------------------------------
def parse_json_like(text):
    import re, json
    m = re.search(r'\{.*\}', text, re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
            parsed.setdefault("score", None)
            parsed.setdefault("matches", [])
            parsed.setdefault("missing", [])
            parsed.setdefault("explanation", "")
            return parsed
        except Exception:
            pass
    return {"score": None, "matches": [], "missing": [], "explanation": text.strip()}

# -------------------------------
# Score Job Description
# -------------------------------
def score_job_description(jd_text, top_k_per_resume=2, candidate_pool_k=200):
    retrieved = retrieve_top_chunks(jd_text, k=candidate_pool_k)
    per_resume = {}
    for r in retrieved:
        per_resume.setdefault(r['resume_id'], []).append(r)

    results = []
    for rid, chunks in per_resume.items():
        top_chunks = sorted(chunks, key=lambda x: x['score'], reverse=True)[:top_k_per_resume]
        prompt = build_prompt(jd_text, top_chunks, rid, max_chunks=top_k_per_resume)
        llm_out = call_llm(prompt)
        parsed = parse_json_like(llm_out)

        # Fallback numeric score from FAISS similarity if missing
        if parsed.get('score') in (None, ""):
            avg_sim = float(np.mean([c['score'] for c in top_chunks]))
            parsed['score'] = int(max(0, min(100, avg_sim * 100)))

        parsed['resume_id'] = int(rid)
        parsed['evidence'] = [c['chunk'] for c in top_chunks]
        results.append(parsed)

    results_sorted = sorted(results, key=lambda x: x['score'], reverse=True)
    return results_sorted
