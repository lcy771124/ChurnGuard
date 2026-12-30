"""Stage AT&T articles for review without changing the live knowledge base."""
import json
import time
from contextlib import redirect_stdout
from io import StringIO
from zipfile import ZipFile, ZIP_DEFLATED
from urllib.parse import urlsplit

import collect_documents as base

ROOT = base.PROJECT_ROOT
STAGE = ROOT / "documents" / "review_02"
SOURCES = [
    ("DOC05", "Understand Your First AT&T Bill", "Billing", "my-account/KM1009257"),
    ("DOC06", "Change Your AT&T Service", "Plan Management", "my-account/KM1010033"),
    ("DOC07", "Learn About AT&T ActiveArmor Internet Security", "Internet Security", "internet/KM1399140"),
    ("DOC08", "Cancel Your Internet or U-verse TV Service", "Cancellation", "my-account/KM1009500"),
    ("DOC09", "Check for Outages in Your Area", "Outages", "wireless/KM1010401"),
]


def valid_files(record):
    for field, folder, suffix in (("raw", "raw", ".html"), ("processed", "processed", ".txt")):
        path = STAGE / folder / (record["document_id"] + suffix)
        if not path.is_file() or base.calculate_checksum(path.read_bytes()) != record.get(field + "_sha256"):
            return False
    return True


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def collect():
    rows = []
    for doc, title, category, slug in SOURCES:
        url = f"https://www.att.com/support/article/{slug}/"
        source = dict(document_id=doc, title=title, category=category, provider="AT&T", url=url)
        cache = STAGE / (doc + ".json")
        row = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        reuse = (row.get("document_id") == doc and row.get("url") == url
                 and row.get("status") == "Extracted - Pending Review" and valid_files(row))
        if not reuse:
            if rows:
                time.sleep(2)
            with redirect_stdout(StringIO()):
                row = base.collect_document(source)
            if row.get("status") != "Download Failed":
                final = urlsplit(row.get("final_url", ""))
                if (final.scheme != "https" or final.hostname not in {"www.att.com", "att.com"}
                        or slug.split("/")[-1] not in final.path or not valid_files(row)):
                    row["status"] = "Review Required"
            save_json(cache, row)
        rows.append(row)
        print(doc, "cached" if reuse else "requested", row.get("http_status", "-"),
              row["status"], row.get("word_count", 0), "words", flush=True)
        if row.get("error"):
            print(row["error"])
    return rows


def main():
    original = base.RAW_DIR, base.PROCESSED_DIR
    base.RAW_DIR, base.PROCESSED_DIR = STAGE / "raw", STAGE / "processed"
    try:
        for folder in (base.RAW_DIR, base.PROCESSED_DIR):
            folder.mkdir(parents=True, exist_ok=True)
        rows = collect()
    finally:
        base.RAW_DIR, base.PROCESSED_DIR = original
    manifest = STAGE / "review_registry.json"
    save_json(manifest, rows)
    output = ROOT / "reports" / "RAG_Document_Review_02.zip"
    output.parent.mkdir(exist_ok=True)
    temp = output.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(manifest, manifest.name)
        for row in rows:
            if valid_files(row):
                path = STAGE / "processed" / (row["document_id"] + ".txt")
                archive.write(path, "processed/" + path.name)
    temp.replace(output)
    print("Verified file pairs:", sum(map(valid_files, rows)), "/ 5")
    print("Review ZIP:", output)
    print("Live registry, chunks and vector store unchanged.")


if __name__ == "__main__":
    main()
