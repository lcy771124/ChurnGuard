"""Collect public telecommunications support documents for ChurnGuard."""

import hashlib
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import requests

from bs4 import BeautifulSoup


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "documents" / "raw"

PROCESSED_DIR = PROJECT_ROOT / "documents" / "processed"

METADATA_DIR = PROJECT_ROOT / "documents" / "metadata"


for directory in [RAW_DIR, PROCESSED_DIR, METADATA_DIR]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


DOCUMENT_SOURCES = [

    {
        "document_id": "DOC01",
        "title": "Sign up for and Manage AutoPay",
        "category": "Payment Management",
        "provider": "AT&T",
        "url": (
            "https://www.att.com/support/article/"
            "my-account/KM1009352/"
        )
    },

    {
        "document_id": "DOC02",
        "title": "Sign up for and Manage Paperless Billing",
        "category": "Billing Management",
        "provider": "AT&T",
        "url": (
            "https://www.att.com/support/article/"
            "my-account/KM1009261/"
        )
    },

    {
        "document_id": "DOC03",
        "title": "Get Help With Your Internet",
        "category": "Internet Troubleshooting",
        "provider": "AT&T",
        "url": (
            "https://www.att.com/support/article/"
            "internet/KM1010340/"
        )
    },

    {
        "document_id": "DOC04",
        "title": "Internet Speed Test",
        "category": "Internet Performance",
        "provider": "AT&T",
        "url": "https://www.att.com/support/speedtest/"
    }
]


def calculate_checksum(content):

    return hashlib.sha256(content).hexdigest()


def extract_document_text(html_content):

    soup = BeautifulSoup(
        html_content,
        "html.parser"
    )

    # Remove non-document elements
    for element in soup.find_all([
        "script",
        "style",
        "noscript",
        "svg",
        "nav",
        "footer",
        "header",
        "form",
        "iframe"
    ]):

        element.decompose()

    content = (
        soup.find("article")
        or soup.find("main")
        or soup.find("body")
        or soup
    )

    text_elements = content.find_all([
        "h1",
        "h2",
        "h3",
        "h4",
        "p",
        "li"
    ])

    lines = []

    for element in text_elements:

        text = " ".join(
            element.stripped_strings
        )

        text = " ".join(text.split())

        if text and text not in lines:

            lines.append(text)

    if not lines:

        return content.get_text(
            separator="\n",
            strip=True
        )

    return "\n\n".join(lines)


def collect_document(source):

    document_id = source["document_id"]

    print("\n" + "-" * 65)

    print("Document:", document_id)

    print("Title:", source["title"])

    print("Source:", source["url"])

    record = {
        **source,
        "retrieved_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "Pending"
    }

    try:

        response = requests.get(
            source["url"],
            timeout=30,
            headers={
                "User-Agent": (
                    "ChurnGuardAcademicProject/1.0"
                ),
                "Accept": "text/html"
            }
        )

        record["http_status"] = response.status_code

        response.raise_for_status()

        raw_path = RAW_DIR / f"{document_id}.html"

        raw_path.write_bytes(
            response.content
        )

        extracted_text = extract_document_text(
            response.content
        )

        word_count = len(
            extracted_text.split()
        )

        record["final_url"] = response.url

        record["raw_file"] = raw_path.name

        record["raw_sha256"] = calculate_checksum(
            response.content
        )

        record["character_count"] = len(
            extracted_text
        )

        record["word_count"] = word_count

        # Prevent empty or obviously incomplete pages
        # from being included automatically
        blocked_phrases = [
            "access denied",
            "request blocked",
            "enable javascript to continue",
            "verify you are human"
        ]

        contains_block_message = any(
            phrase in extracted_text.lower()
            for phrase in blocked_phrases
        )

        if (
            word_count < 80
            or contains_block_message
        ):

            record["status"] = "Review Required"

            print("Status: Review Required")

        else:

            record["status"] = "Extracted - Pending Review"

            print("Status: Extracted - Pending Review")

        processed_path = (
            PROCESSED_DIR / f"{document_id}.txt"
        )

        processed_path.write_text(
            extracted_text,
            encoding="utf-8"
        )

        record["processed_file"] = (
            processed_path.name
        )

        record["processed_sha256"] = calculate_checksum(
            processed_path.read_bytes()
        )

        print("HTTP status:", response.status_code)

        print("Word count:", word_count)

        print("Character count:", len(extracted_text))

        print("\nText preview:")

        print(extracted_text[:400])

    except requests.RequestException as error:

        record["status"] = "Download Failed"

        record["error"] = str(error)

        print("Status: Download Failed")

        print("Error:", error)

    return record


def main():

    print("=" * 65)

    print("CHURNGUARD KNOWLEDGE BASE COLLECTION")

    print("=" * 65)

    records = []

    for source in DOCUMENT_SOURCES:

        record = collect_document(source)

        records.append(record)

        time.sleep(2)

    registry_path = (
        METADATA_DIR / "document_registry.json"
    )

    registry_path.write_text(
        json.dumps(
            records,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)

    print("DOCUMENT COLLECTION SUMMARY")

    print("=" * 65)

    for record in records:

        print(
            f"{record['document_id']} | "
            f"{record['status']} | "
            f"{record.get('word_count', 0)} words"
        )

    print("\nTotal document sources:", len(records))

    print("Registry saved to:", registry_path)

    print("\nDocument collection completed.")


if __name__ == "__main__":

    main()
