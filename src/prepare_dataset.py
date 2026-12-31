import json
from pathlib import Path

RAW_FILE = Path("data/raw/kapalkundala.json")
OUTPUT_FILE = Path("data/processed/kapalkundala_processed.json")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(RAW_FILE, "r", encoding="utf-8") as file:
    raw_data = json.load(file)

processed_data = []

for index, (title, chapter) in enumerate(raw_data.items(), start=1):

    text = chapter["text"].strip()

    processed_data.append({
        "id": index,
        "title": title,
        "text": text,
        "source": chapter["source"]
    })

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        processed_data,
        file,
        ensure_ascii=False,
        indent=2
    )

print("Dataset preparation completed!")
print("Total documents:", len(processed_data))
print("Output file:", OUTPUT_FILE)
print("\nFirst document preview:")
print("ID:", processed_data[0]["id"])
print("Title:", processed_data[0]["title"])
print("Characters:", len(processed_data[0]["text"]))