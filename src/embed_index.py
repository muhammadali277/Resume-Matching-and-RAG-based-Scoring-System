# src/embed_index.py
import pickle
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# Paths
ROOT = Path(__file__).resolve().parents[1]
MAPPINGS_PATH = ROOT / "models" / "mappings.pkl"
FAISS_INDEX_PATH = ROOT / "models" / "faiss_index.bin"
EMBEDDINGS_PATH = ROOT / "models" / "chunk_embeddings.npy"

# Load mappings
with open(MAPPINGS_PATH, 'rb') as f:
    mappings = pickle.load(f)

chunk_texts = mappings['chunk_texts']
print(f"Total chunks to embed: {len(chunk_texts)}")

# Load Sentence Transformer model
model_name = "all-mpnet-base-v2"  # you can change this in future
model = SentenceTransformer(model_name)

# Generate embeddings
embeddings = model.encode(chunk_texts, show_progress_bar=True, convert_to_numpy=True)
print("Embeddings generated:", embeddings.shape)

# Normalize embeddings 
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
norms[norms == 0] = 1.0
embeddings = embeddings / norms

# Save embeddings for reuse
np.save(EMBEDDINGS_PATH, embeddings)

# Create FAISS index 
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)  
index.add(embeddings)
print("FAISS index created with", index.ntotal, "vectors")

# Save FAISS index
faiss.write_index(index, str(FAISS_INDEX_PATH))
print("FAISS index saved at:", FAISS_INDEX_PATH)
