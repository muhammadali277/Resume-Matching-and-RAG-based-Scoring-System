import pickle
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[1]
MAPPINGS_PATH = ROOT / "models" / "mappings.pkl"

# Load mappings
with open(MAPPINGS_PATH, "rb") as f:
    mappings = pickle.load(f)

chunk_texts = mappings['chunk_texts']
resume_ids = mappings['resume_ids']
rows_meta = mappings.get('rows_meta', None)


def search_resume(resume_id):
    print("\n==============================")
    print(" SEARCH RESULTS FOR RESUME ID:", resume_id)
    print("==============================\n")

    # 1. Show all chunks from that resume
    print("🔹 Extracting all text chunks belonging to this resume...\n")
    chunks = []
    for i, rid in enumerate(resume_ids):
        if rid == resume_id:
            chunks.append(chunk_texts[i])

    if not chunks:
        print("❌ No resume found with this ID.")
        return
    
    # 2. Rebuild full text
    full_resume = "\n".join(chunks)
    print("🔹 Reconstructed Resume Text:\n")
    print(full_resume)

    print("\n==============================")

    # 3. Optional: If rows_meta contains metadata, show it
    if rows_meta:
        print("\n🔍 Metadata:")
        for row in rows_meta:
            if row.get("resume_id") == resume_id:
                print(row)
                break


if __name__ == "__main__":
    rid = int(input("Enter Resume ID to search: "))
    search_resume(rid)
