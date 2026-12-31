import json
import re
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

INPUT_FILE = Path("data/processed/kapalkundala_processed.json")
OUTPUT_FILE = Path("data/processed/kapalkundala_chunks.json")

BOOK_TITLE = "কপালকুণ্ডলা"
AUTHOR = "বঙ্কিমচন্দ্র চট্টোপাধ্যায়"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)


def clean_text(text):
    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Remove book and author metadata
        if line in [BOOK_TITLE, AUTHOR, "১৮৭০"]:
            continue

        # Remove page navigation symbols
        if line in ["◄", "►", "(", ")", "পৃ.", "-", "—"]:
            continue

        # Remove page numbers and page ranges
        if re.fullmatch(r"[০-৯0-9]+(?:\s*[-–]\s*[০-৯0-9]+)?", line):
            continue

        # Remove chapter navigation headings
        if re.match(
            r"^(প্রথম|দ্বিতীয়|তৃতীয়|চতুর্থ) খণ্ড\s*[—-]",
            line
        ):
            continue

        # Remove standalone chapter headings
        if line in [
            "কপালকুণ্ডলা।",
            "প্রথম খণ্ড।",
            "দ্বিতীয় খণ্ড।",
            "তৃতীয় খণ্ড।",
            "চতুর্থ খণ্ড।"
        ]:
            continue

        if re.match(
            r"^(প্রথম|দ্বিতীয়|তৃতীয়|চতুর্থ|পঞ্চম|ষষ্ঠ|সপ্তম|অষ্টম|নবম|দশম) পরিচ্ছেদ।?$",
            line
        ):
            continue

        cleaned_lines.append(line)

    return " ".join(cleaned_lines)


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["। ", " ", ""]
)

chunks = []

for document in documents:
    cleaned = clean_text(document["text"])

    split_texts = text_splitter.split_text(cleaned)

    for index, chunk_text in enumerate(split_texts):
        if len(chunk_text.strip()) == 0:
            continue

        chunks.append({
            "chunk_id": f'{document["id"]}_{index}',
            "document_id": document["id"],
            "title": document["title"],
            "text": chunk_text.strip(),
            "source": document["source"]
        })

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)

sizes = [len(chunk["text"]) for chunk in chunks]

print("Cleaning and re-chunking completed!")
print("Total documents:", len(documents))
print("Total chunks:", len(chunks))
print("Minimum chunk size:", min(sizes))
print("Maximum chunk size:", max(sizes))
print("Average chunk size:", round(sum(sizes) / len(sizes)))

print("\nFirst cleaned chunk preview:")
print(chunks[0]["text"][:500])