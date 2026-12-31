
import requests
import json
import time
from pathlib import Path
from bs4 import BeautifulSoup

# ==========================================
# CONFIGURATION
# ==========================================

API_URL = "https://bn.wikisource.org/w/api.php"

BOOK_TITLE = "কপালকুণ্ডলা (বঙ্কিমচন্দ্র চট্টোপাধ্যায়, ১৮৭০)"

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DIR / "kapalkundala.json"
FAILED_FILE = RAW_DIR / "kapalkundala_failed.json"

HEADERS = {
    "User-Agent": "KapalkundalaRAG/1.0 (Educational project)"
}

session = requests.Session()
session.headers.update(HEADERS)


# ==========================================
# LOAD EXISTING DATA
# ==========================================

def load_existing_data():

    if OUTPUT_FILE.exists():

        with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        print("Already saved:", len(data))
        return data

    return {}


# ==========================================
# SAVE DATA
# ==========================================

def save_data(data):

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


# ==========================================
# GET ALL CHAPTER LINKS
# ==========================================

def get_all_chapters():

    params = {
        "action": "parse",
        "page": BOOK_TITLE,
        "prop": "links",
        "format": "json"
    }

    response = session.get(
        API_URL,
        params=params,
        timeout=40
    )

    response.raise_for_status()

    result = response.json()

    if "error" in result:
        raise Exception(result["error"])

    links = result["parse"]["links"]

    chapters = [
        item["*"]
        for item in links
        if item.get("ns") == 0
        and item["*"].startswith(BOOK_TITLE + "/")
    ]

    # Duplicate বাদ দেওয়া
    chapters = list(dict.fromkeys(chapters))

    return chapters


# ==========================================
# DOWNLOAD ONE CHAPTER
# ==========================================

def download_chapter(chapter_title):

    params = {
        "action": "parse",
        "page": chapter_title,
        "prop": "text",
        "format": "json",
        "maxlag": 5
    }

    for attempt in range(1, 5):

        try:

            response = session.get(
                API_URL,
                params=params,
                timeout=40
            )

            # Rate limit handling
            if response.status_code == 429:

                retry_after = response.headers.get("Retry-After")

                if retry_after and retry_after.isdigit():
                    wait_time = int(retry_after)
                else:
                    wait_time = 20 * (2 ** (attempt - 1))

                print(
                    f"HTTP 429. Waiting {wait_time} seconds..."
                )

                time.sleep(wait_time)
                continue

            response.raise_for_status()

            result = response.json()

            if "error" in result:
                raise Exception(result["error"])

            html = result["parse"]["text"]["*"]

            soup = BeautifulSoup(html, "html.parser")

            for tag in soup(["script", "style", "sup"]):
                tag.decompose()

            chapter_text = soup.get_text(
                separator="\n",
                strip=True
            )

            if len(chapter_text) < 500:
                raise Exception(
                    f"Text too short: {len(chapter_text)} characters"
                )

            return chapter_text

        except Exception as error:

            print(f"Attempt {attempt} failed:", error)

            if attempt < 4:

                wait_time = 15 * (2 ** (attempt - 1))

                print(f"Waiting {wait_time} seconds...")
                time.sleep(wait_time)

    return None


# ==========================================
# MAIN DOWNLOAD PROCESS
# ==========================================

def main():

    book_data = load_existing_data()

    print("\nFetching chapter list from Wikisource...")

    chapters = get_all_chapters()

    print("Total chapters on Wikisource:", len(chapters))

    successful = 0
    skipped = 0
    failed = []

    print("\nStarting full book download...\n")

    for index, chapter_title in enumerate(chapters, 1):

        # IMPORTANT:
        # API থেকে পাওয়া chapter_title-এ
        # বইয়ের নাম আগে থেকেই আছে।
        # তাই আবার BOOK_TITLE যোগ করা যাবে না।

        full_title = chapter_title

        # Previously downloaded chapter skip
        if full_title in book_data:

            print(f"{index:02d}. Already saved: {full_title}")
            skipped += 1
            continue

        print(f"\n{index:02d}. Downloading: {full_title}")

        chapter_text = download_chapter(full_title)

        if chapter_text:

            book_data[full_title] = {
                "title": full_title,
                "text": chapter_text,
                "source": "Wikimedia Wikisource"
            }

            # প্রতিটি অধ্যায়ের পরপর save
            save_data(book_data)

            successful += 1

            print(
                f"SUCCESS: {len(chapter_text)} characters saved."
            )

        else:

            failed.append(full_title)

            print("FAILED:", full_title)

        # Wikimedia server-কে বিরতি দেওয়া
        time.sleep(8)

    # ======================================
    # FINAL REPORT
    # ======================================

    with open(
        FAILED_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            failed,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n========== FINAL DOWNLOAD REPORT ==========")

    print("Total chapters:", len(chapters))
    print("Previously saved:", skipped)
    print("Newly downloaded:", successful)
    print("Still failed:", len(failed))
    print("Total saved:", len(book_data))

    print("\nJSON file:", OUTPUT_FILE)

    if len(book_data) == len(chapters) and not failed:

        print("\nSUCCESS: All chapters downloaded!")

    else:

        print("\nSome chapters still need attention.")
        print("Failed chapter list:", FAILED_FILE)


if __name__ == "__main__":
    main()
