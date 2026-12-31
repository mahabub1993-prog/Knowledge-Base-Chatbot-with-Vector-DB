from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded successfully!")

sentences = [
    "passage: নবকুমার কপালকুণ্ডলাকে বিবাহ করেন।",
    "passage: কপালকুণ্ডলার সঙ্গে নবকুমারের বিবাহ হয়।",
    "passage: বাংলাদেশের রাজধানী ঢাকা।"
]

embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

print("\nEmbedding Test Completed!")
print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)
print("Vector dimension:", embeddings.shape[1])

print("\nFirst vector preview:")
print(embeddings[0][:10])