"""Merge reviewed AT&T snapshots into ChurnGuard. Run before rebuilding Qdrant."""
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "documents"
STAGE = DOC / "review_02"
REG = DOC / "metadata/document_registry.json"
SUMMARY = DOC / "metadata/processing_summary.json"
CHUNKS = DOC / "chunks/knowledge_chunks.json"
# Paragraph offsets are valid only for these exact reviewed snapshots.
SNAPSHOTS = {'DOC05': ('https://www.att.com/support/article/my-account/KM1009257/',
           '097bce0b06254102809fb94b9262760004f8239fb07bd83c8cc25392cbcd7480'),
 'DOC06': ('https://www.att.com/support/article/my-account/KM1010033/',
           'e430cf40af521c75d1b7b93bc9116f99b5b2df48f97ffa140ee1684a2b3372dc'),
 'DOC07': ('https://www.att.com/support/article/internet/KM1399140/',
           'b999013a7d26789f4c53e52a1b0c055349e5aa3141b773c15fa9d5fb9e13971b'),
 'DOC08': ('https://www.att.com/support/article/my-account/KM1009500/',
           '318f668530f5472fef2f2b74f3afda0df29658d56c984e3ea59303c3036a3725'),
 'DOC09': ('https://www.att.com/support/article/wireless/KM1010401/',
           '4685da6c699ff157ed5c20973b30652d3c71444646a0f9b3ab91e43749e480c8')}

SECTIONS = {
    "DOC05": [
        ("First bill, one-time fees and installments", [4,6,7,8,10,11,12,13]),
        ("Advance billing and partial-month charges", [13,15,16,17,18,19,20,21]),
        ("Taxes and tracking monthly bills", [23,27,28,29,30,31])],
    "DOC06": [
        ("Change wireless or internet service online", [5,6,7,8,9]),
        ("Compare plans and check local availability", [11,12,13,14,15,16])],
    "DOC07": [
        ("Network protection for connected devices", [5,6]),
        ("Eligibility and setup in Smart Home Manager", [8,9,10,11,12]),
        ("Threat notifications and antivirus protection", list(range(14,21))),
        ("Advanced security features", list(range(22,27)))],
    "DOC08": [
        ("Internet cancellation, commitment fees and timing", [4,7,8,9,12]),
        ("Alternatives to cancelling AT&T Internet", [13,14,15,16,17]),
        ("Internet Air cancellation and bundle discounts", [22,23,25]),
        ("Contact for internet or U-verse TV cancellation", [4,18,19,26,27])],
    "DOC09": [("Wireless and internet outage checks", [5,6])]
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def encode(value):
    return json.dumps(value, ensure_ascii=False, indent=4).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    registry, summary, chunks = map(read, (REG, SUMMARY, CHUNKS))
    first = {f"DOC{i:02d}" for i in range(1,5)}
    for rows in (registry, summary, chunks):
        ids = {r["document_id"] for r in rows}
        if not first <= ids <= first | set(SECTIONS):
            raise ValueError("Unexpected document IDs. No changes made.")
        rows[:] = [r for r in rows if r["document_id"] in first]
    if (len(registry), len(summary), len(chunks)) != (4,4,13):
        raise ValueError("Expected four baseline documents and 13 chunks.")
    records = {r["document_id"]: r for r in read(STAGE / "review_registry.json")}
    changes = {}
    for doc, rules in SECTIONS.items():
        row = records[doc].copy()
        url, expected = SNAPSHOTS[doc]
        data = (STAGE / "processed" / f"{doc}.txt").read_bytes()
        if (digest(data) != expected or row["processed_sha256"] != expected
                or row["url"] != url or row["final_url"] != url):
            raise ValueError(f"{doc} differs from reviewed snapshot. Review again.")
        changes[DOC / "processed" / f"{doc}.txt"] = data
        raw = STAGE / "raw" / f"{doc}.html"
        if raw.exists():
            html = raw.read_bytes()
            if digest(html) != row["raw_sha256"]:
                raise ValueError(f"{doc} raw checksum mismatch")
            changes[DOC / "raw" / raw.name] = html
        else:
            row["raw_file"] = None
        row["collection_status"] = row["status"]
        row["status"] = "Reviewed - Selected sections"
        if doc == "DOC09":
            row["scope"] = "General outage checks only. No live status or alert setup instructions."
        registry.append(row)
        text = data.decode("utf-8").replace("\r\n", "\n")
        lines = re.split(r"\n\n", text.strip())
        if doc == "DOC06":
            lines[16] = lines[16].split(" Find out")[0] + " Find out which offers are available in your area."
        parts = ["# " + row["title"]]
        for i, (heading, indexes) in enumerate(rules, 1):
            body = "\n\n".join(lines[j].replace(" .", ".").replace(" ®", "®") for j in indexes)
            parts.append(f"## {heading}\n\n{body}")
            content = f"{row['title']}\n{heading}\n\n{body}"
            chunks.append(dict(chunk_id=f"{doc}_CH{i:02d}", document_id=doc,
                               title=row["title"], section=heading, category=row["category"],
                               provider=row["provider"], source_url=url, retrieved_at_utc=row["retrieved_at_utc"],
                               text=content, word_count=len(content.split()), character_count=len(content)))
        cleaned = "\n\n".join(parts)
        changes[DOC / "cleaned" / f"{doc}.md"] = cleaned.encode()
        summary.append(dict(document_id=doc, title=row["title"], original_words=len(text.split()),
                            cleaned_words=len(cleaned.split()), chunks=len(rules), source_url=url))
        print(doc, "reviewed chunks:", len(rules))
    if len(chunks) != 27 or len({c["chunk_id"] for c in chunks}) != 27:
        raise ValueError("Unexpected chunk count or duplicate ID")
    for path, data in changes.items():
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path}")
    changes.update({REG: encode(registry), SUMMARY: encode(summary), CHUNKS: encode(chunks)})
    backup = ROOT / "reports/RAG_before_expansion.zip"
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        with ZipFile(backup, "x", ZIP_DEFLATED) as archive:
            for path in (REG, SUMMARY, CHUNKS):
                archive.write(path, path.relative_to(ROOT))
    for path, data in changes.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    print("Documents:", len(registry))
    print("Baseline chunks: 13 | Added: 14 | Total:", len(read(CHUNKS)))
    print("Backup:", backup)
    print("Expansion complete. Rebuild Qdrant next.")


if __name__ == "__main__":
    main()
