import json

with open("vector_store/chunk_metadata.json", encoding="utf-8-sig") as f:
    data = json.load(f)

target_ids = [
    "20_3", "17_0", "13_1", "31_10",
    "15_6", "17_5", "15_7", "17_4",
    "31_8", "12_4", "3_1", "16_0"
]

for chunk_id in target_ids:
    item = next(
        (x for x in data if x["chunk_id"] == chunk_id),
        None
    )

    if item:
        print("\n" + "=" * 85)
        print("CHUNK:", chunk_id)
        print("CHAPTER:", item["title"])
        print("TEXT:", item["text"][:900])

print("\n" + "=" * 85)
print("LAST DOCUMENT INFORMATION")

max_doc = max(x["document_id"] for x in data)

last_doc = [
    x for x in data
    if x["document_id"] == max_doc
]

for item in last_doc:
    print("\nCHUNK:", item["chunk_id"])
    print("CHAPTER:", item["title"])
    print("TEXT:", item["text"][-900:])
