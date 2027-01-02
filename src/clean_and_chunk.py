import json
import re
import unicodedata
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/processed/kapalkundala_processed.json"
OUTPUT_FILE = BASE_DIR / "data/processed/kapalkundala_chunks.json"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def clean_text(text):
    text = unicodedata.normalize("NFC", str(text))

    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Remove standalone page numbers
        if re.fullmatch(
            r"[০-৯0-9]+(?:\s*[-–—]\s*[০-৯0-9]+)?",
            line
        ):
            continue

        # Remove navigation symbols only
        if line in ["◄", "►", "◀", "▶", "←", "→"]:
            continue

        # Remove standalone page labels
        if re.fullmatch(r"পৃষ্ঠা\s*[০-৯0-9]+", line):
            continue

        cleaned_lines.append(line)

    # Preserve paragraph boundaries
    text = "\n".join(cleaned_lines)

    # Normalize excessive spaces without flattening paragraphs
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def main():

    print("Loading processed book...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    with open(INPUT_FILE, "r", encoding="utf-8-sig") as file:
        documents = json.load(file)

    if not documents:
        raise ValueError("No documents found.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            "। ",
            "।",
            "? ",
            "! ",
            " ",
            ""
        ],
        length_function=len,
        keep_separator=True
    )

    chunks = []

    for document in documents:

        cleaned = clean_text(document["text"])

        if not cleaned:
            continue

        split_texts = splitter.split_text(cleaned)

        for index, chunk_text in enumerate(split_texts):

            chunk_text = chunk_text.strip()

            if not chunk_text:
                continue

            chunks.append({
                "chunk_id": f'{document["id"]}_{index}',
                "document_id": document["id"],
                "title": document["title"],
                "text": chunk_text,
                "source": document["source"]
            })

    if not chunks:
        raise ValueError("No chunks generated.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    sizes = [len(chunk["text"]) for chunk in chunks]

    print("\n========== CHUNKING REPORT ==========")
    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))
    print("Chunk size:", CHUNK_SIZE)
    print("Chunk overlap:", CHUNK_OVERLAP)
    print("Minimum chunk size:", min(sizes))
    print("Maximum chunk size:", max(sizes))
    print("Average chunk size:", round(sum(sizes) / len(sizes)))

    print("\nFirst chunk preview:")
    print(chunks[0]["text"][:500])

    print("\nSaved:", OUTPUT_FILE)
    print("SUCCESS: Chunking completed!")


if __name__ == "__main__":
    main()
