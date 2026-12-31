import json
from pathlib import Path

file_path = Path("data/raw/kapalkundala.json")

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)

print("Total chapters:", len(data))

empty_chapters = []
short_chapters = []
total_characters = 0

for title, chapter in data.items():
    text = chapter.get("text", "").strip()
    total_characters += len(text)

    if not text:
        empty_chapters.append(title)

    if len(text) < 1000:
        short_chapters.append((title, len(text)))

print("Total characters:", total_characters)
print("Empty chapters:", len(empty_chapters))
print("Short chapters:", len(short_chapters))

if empty_chapters:
    print("\nEmpty chapter list:")
    for title in empty_chapters:
        print(title)

if short_chapters:
    print("\nShort chapter list:")
    for title, length in short_chapters:
        print(f"{title}: {length} characters")

if len(data) == 32 and not empty_chapters:
    print("\nSUCCESS: Data validation passed!")
else:
    print("\nWARNING: Please review the dataset.")