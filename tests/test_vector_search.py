
import json
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "vector_store"

INDEX_FILE = VECTOR_DIR / "faiss.index"
METADATA_FILE = VECTOR_DIR / "chunk_metadata.json"

MODEL_NAME = "intfloat/multilingual-e5-small"

# Load metadata
print("Loading metadata...")
with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

# Load FAISS index
print("Loading FAISS index...")
index = faiss.read_index(str(INDEX_FILE))

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# User question
question = "নবকুমার কাকে বিবাহ করেছিলেন?"

# E5 query prefix
query = "query: " + question

print("\nSearching for:", question)

# Generate query embedding
query_vector = model.encode(
    [query],
    normalize_embeddings=True
)

# Search top 3 relevant chunks
scores, indices = index.search(query_vector, 3)

print("\n========== SEARCH RESULTS ==========")

for rank, idx in enumerate(indices[0], start=1):
    if idx == -1:
        continue

    result = metadata[idx]

    print(f"\n--- Result {rank} ---")
    print("Chunk ID:", result["chunk_id"])
    print("Chapter:", result["title"])
    print("Similarity Score:", round(float(scores[0][rank - 1]), 4))
    print("Text:", result["text"])

print("\nSUCCESS: Vector search completed!")
