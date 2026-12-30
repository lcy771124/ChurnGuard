"""Clean and segment reviewed ChurnGuard knowledge documents."""

import hashlib
import json
import re

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCUMENT_DIR = PROJECT_ROOT / "documents"

PROCESSED_DIR = DOCUMENT_DIR / "processed"

CLEANED_DIR = DOCUMENT_DIR / "cleaned"

CHUNK_DIR = DOCUMENT_DIR / "chunks"

METADATA_DIR = DOCUMENT_DIR / "metadata"


for directory in [CLEANED_DIR, CHUNK_DIR]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# Topic boundaries identified during document review
DOCUMENT_RULES = {

    "DOC01": {

        "start": "Set up AutoPay",

        "stop": "FREQUENTLY ASKED QUESTIONS",

        "headings": [
            "Set up AutoPay",
            "Pause AutoPay",
            "Stop AutoPay"
        ]
    },

    "DOC02": {

        "start": "Manage paperless settings",

        "stop": "Was this info helpful?",

        "headings": [
            "Manage paperless settings",
            "Update billing email address",
            "Get a monthly discount"
        ]
    },

    "DOC03": {

        "start": "Restart equipment",

        "stop": "Was this info helpful?",

        "headings": [
            "Restart equipment",
            "Equipment status lights",
            "Service outages",
            "Browsing or connection issues",
            "Internet connections",
            "Issues with other services"
        ]
    },

    "DOC04": {

        "start": "Internet speed FAQ",

        "stop": "Watch & learn",

        "headings": [
            "Internet speed FAQ"
        ]
    }
}


def normalise_text(text):
    """Normalise whitespace while preserving paragraph boundaries."""

    text = text.replace("\u00a0", " ")

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\s+([.,;:!?])",
        r"\1",
        text
    )

    return text.strip()


def extract_reviewed_sections(text, rules):
    """Extract reviewed document sections."""

    paragraphs = [
        normalise_text(paragraph)
        for paragraph in re.split(
            r"\n\s*\n",
            text
        )
        if paragraph.strip()
    ]

    start_marker = rules["start"]

    stop_marker = rules["stop"]

    if start_marker not in paragraphs:

        raise ValueError(
            f"Missing start marker: {start_marker}"
        )

    start_index = paragraphs.index(
        start_marker
    )

    if stop_marker not in paragraphs:

        raise ValueError(
            f"Missing stop marker: {stop_marker}"
        )

    stop_index = paragraphs.index(
        stop_marker,
        start_index + 1
    )

    selected = paragraphs[
        start_index:stop_index
    ]

    sections = []

    current_heading = None

    current_content = []

    for paragraph in selected:

        if paragraph in rules["headings"]:

            if current_heading is not None:

                sections.append({
                    "heading": current_heading,
                    "paragraphs": current_content
                })

            current_heading = paragraph

            current_content = []

        elif current_heading is not None:

            current_content.append(paragraph)

    if current_heading is not None:

        sections.append({
            "heading": current_heading,
            "paragraphs": current_content
        })

    found_headings = [
        section["heading"]
        for section in sections
    ]

    if found_headings != rules["headings"]:

        raise ValueError(
            f"Unexpected section headings: {found_headings}"
        )

    return sections


def refine_sections(document_id, sections):
    """Apply document-specific semantic grouping."""

    if document_id == "DOC03":

        by_heading = {
            section["heading"]: section["paragraphs"]
            for section in sections
        }

        return [
            {
                "heading": "Restart equipment",
                "paragraphs": by_heading[
                    "Restart equipment"
                ]
            },
            {
                "heading": (
                    "Equipment status and service outages"
                ),
                "paragraphs": (
                    by_heading["Equipment status lights"]
                    + by_heading["Service outages"]
                )
            },
            {
                "heading": (
                    "Internet connection and browsing issues"
                ),
                "paragraphs": (
                    by_heading["Browsing or connection issues"]
                    + by_heading["Internet connections"]
                    + by_heading["Issues with other services"]
                )
            }
        ]

    if document_id == "DOC04":

        paragraphs = sections[0]["paragraphs"]

        groups = {
            "Device and gateway speed tests": [],
            "Download and upload speeds": [],
            "Factors affecting internet speed": [],
            "Network latency and jitter": []
        }

        current_group = "Device and gateway speed tests"

        for paragraph in paragraphs:

            if paragraph.startswith(
                ("Download speeds", "Upload speeds")
            ):

                current_group = (
                    "Download and upload speeds"
                )

            elif paragraph.startswith(
                ("Your device speed", "Your speed results")
            ):

                current_group = (
                    "Factors affecting internet speed"
                )

            elif paragraph.startswith(
                ("Ping,", "Jitter")
            ):

                current_group = (
                    "Network latency and jitter"
                )

            groups[current_group].append(
                paragraph
            )

        return [
            {
                "heading": heading,
                "paragraphs": content
            }

            for heading, content in groups.items()
        ]

    return sections


def main():

    registry_path = (
        METADATA_DIR / "document_registry.json"
    )

    with registry_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        registry = json.load(file)

    registry_by_id = {
        record["document_id"]: record
        for record in registry
    }

    all_chunks = []

    document_summary = []

    print("=" * 65)

    print("CHURNGUARD KNOWLEDGE BASE PREPARATION")

    print("=" * 65)

    for document_id, rules in DOCUMENT_RULES.items():

        record = registry_by_id[document_id]

        input_path = (
            PROCESSED_DIR / record["processed_file"]
        )

        actual_hash = hashlib.sha256(
            input_path.read_bytes()
        ).hexdigest()

        if actual_hash != record["processed_sha256"]:

            raise ValueError(
                f"Checksum mismatch: {document_id}"
            )

        raw_text = input_path.read_text(
            encoding="utf-8"
        )

        sections = extract_reviewed_sections(
            raw_text,
            rules
        )

        sections = refine_sections(
            document_id,
            sections
        )

        cleaned_parts = [
            f"# {record['title']}"
        ]

        print("\n" + "-" * 65)

        print("Document:", document_id)

        print("Title:", record["title"])

        for index, section in enumerate(
            sections,
            start=1
        ):

            heading = section["heading"]

            content = "\n\n".join(
                section["paragraphs"]
            ).strip()

            if not content:

                raise ValueError(
                    f"Empty section: {document_id} / {heading}"
                )

            chunk_id = (
                f"{document_id}_CH{index:02d}"
            )

            chunk_text = (
                f"{record['title']}\n"
                f"{heading}\n\n"
                f"{content}"
            )

            chunk = {

                "chunk_id": chunk_id,

                "document_id": document_id,

                "title": record["title"],

                "section": heading,

                "category": record["category"],

                "provider": record["provider"],

                "source_url": record["url"],

                "retrieved_at_utc":
                    record["retrieved_at_utc"],

                "text": chunk_text,

                "word_count": len(
                    chunk_text.split()
                ),

                "character_count": len(
                    chunk_text
                )
            }

            all_chunks.append(chunk)

            cleaned_parts.append(
                f"## {heading}\n\n{content}"
            )

            print(
                f"{chunk_id} | "
                f"{chunk['word_count']} words | "
                f"{heading}"
            )

        cleaned_text = "\n\n".join(
            cleaned_parts
        )

        cleaned_path = (
            CLEANED_DIR / f"{document_id}.md"
        )

        cleaned_path.write_text(
            cleaned_text,
            encoding="utf-8"
        )

        document_summary.append({

            "document_id": document_id,

            "title": record["title"],

            "original_words": len(
                raw_text.split()
            ),

            "cleaned_words": len(
                cleaned_text.split()
            ),

            "chunks": len(sections),

            "source_url": record["url"]
        })

    # Validate chunk uniqueness
    identifiers = [
        chunk["chunk_id"]
        for chunk in all_chunks
    ]

    assert len(identifiers) == len(
        set(identifiers)
    )

    assert all(
        chunk["source_url"].startswith("https://")
        for chunk in all_chunks
    )

    # Save structured knowledge chunks
    chunk_path = CHUNK_DIR / "knowledge_chunks.json"

    with chunk_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save processing summary
    summary_path = (
        METADATA_DIR / "processing_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            document_summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)

    print("KNOWLEDGE BASE PREPARATION SUMMARY")

    print("=" * 65)

    for record in document_summary:

        print(
            f"{record['document_id']} | "
            f"Original: {record['original_words']} | "
            f"Cleaned: {record['cleaned_words']} | "
            f"Chunks: {record['chunks']}"
        )

    print("\nTotal documents:", len(document_summary))

    print("Total chunks:", len(all_chunks))

    print(
        "Longest chunk:",
        max(
            chunk["word_count"]
            for chunk in all_chunks
        ),
        "words"
    )

    print(
        "Shortest chunk:",
        min(
            chunk["word_count"]
            for chunk in all_chunks
        ),
        "words"
    )

    print("\nChunk file:", chunk_path)

    print("Summary file:", summary_path)

    print("\nKnowledge base preparation completed.")


if __name__ == "__main__":

    main()
