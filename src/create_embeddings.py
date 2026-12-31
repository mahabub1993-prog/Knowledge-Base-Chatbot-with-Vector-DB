import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"

INPUT_FILE = Path("data/processed/kapalkundala_chunks.json")

VECTOR_DIR = Path("vector_store")
VECTOR_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDINGS_FILE = VECTOR_DIR / "embeddings.npy"
METADATA_FILE = VECTOR_DIR / "chunk_metadata.json"

print("Loading chunks...")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total chunks:", len(chunks))

print("\nLoading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded!")

# E5 requires passage: prefix for document embeddings
texts = [
    "passage: " + chunk["text"]
    for chunk in chunks
]

print("\nGenerating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

# Save numerical vectors
np.save(EMBEDDINGS_FILE, embeddings)

# Save corresponding chunk information
with open(METADATA_FILE, "w", encoding="utf-8") as file:
    json.dump(
        chunks,
        file,
        ensure_ascii=False,
        indent=2
    )

print("\n========== EMBEDDING REPORT ==========")

print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Vector dimension:", embeddings.shape[1])
print("All vectors finite:", np.isfinite(embeddings).all())

print("\nSaved files:")
print(EMBEDDINGS_FILE)
print(METADATA_FILE)

print("\nSUCCESS: All embeddings generated!")