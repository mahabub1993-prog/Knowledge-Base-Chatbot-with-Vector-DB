
import json
import numpy as np
import faiss
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "vector_store"

EMBEDDINGS_FILE = VECTOR_DIR / "embeddings.npy"
METADATA_FILE = VECTOR_DIR / "chunk_metadata.json"
INDEX_FILE = VECTOR_DIR / "faiss.index"

print("Loading embeddings...")

embeddings = np.load(EMBEDDINGS_FILE)

print("Embedding shape:", embeddings.shape)

# Convert vectors to FAISS-compatible format
embeddings = embeddings.astype("float32")

# Create FAISS index for cosine similarity
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)

# Add vectors to the index
index.add(embeddings)

# Save FAISS index
faiss.write_index(index, str(INDEX_FILE))

print("\n========== FAISS REPORT ==========")
print("Total vectors:", index.ntotal)
print("Vector dimension:", index.d)
print("Index type: IndexFlatIP")
print("\nSUCCESS: FAISS index created!")
