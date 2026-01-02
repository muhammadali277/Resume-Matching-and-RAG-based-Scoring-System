# src/run_query.py
import argparse
from pathlib import Path
from rag_match import score_job_description, rows_meta

# -----------------------
# Argument parser
# -----------------------
parser = argparse.ArgumentParser(description="RAG Resume Matching")
parser.add_argument(
    "--jd_file", type=str, required=True, help="Path to the job description text file"
)
parser.add_argument(
    "--top", type=int, default=5, help="Number of top resumes to return"
)
args = parser.parse_args()

jd_path = Path(args.jd_file)
if not jd_path.is_file():
    print(f"Error: JD file '{args.jd_file}' does not exist.")
    exit(1)

# -----------------------
# Read job description
# -----------------------
with open(jd_path, "r", encoding="utf-8") as f:
    jd_text = f.read().strip()

# -----------------------
# Score resumes
# -----------------------
print("Running retrieval + RAG scoring...")
results = score_job_description(jd_text, top_k_per_resume=3, candidate_pool_k=200)

# -----------------------
# Display top results
# -----------------------
print(f"\nTop {args.top} matching resumes:\n")
for res in results[:args.top]:
    print(f"Resume ID: {res['resume_id']}")
    print(f"Score: {res['score']}")
    print(f"Top Matches: {res['matches']}")
    print(f"Missing / Weak Skills: {res['missing']}")
    print(f"Explanation: {res['explanation']}")
    print("-" * 60)
