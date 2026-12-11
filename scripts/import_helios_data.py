"""Import real-world datasets into a provenance-tracked local cache."""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from helios.data.importers import (
    ALIBABA_SHA256,
    ALIBABA_URL,
    EMBER_URL,
    import_alibaba,
    import_ember,
    sha256_file,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["alibaba", "ember"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()
    digest = sha256_file(args.input)
    if args.source == "alibaba":
        if digest != ALIBABA_SHA256:
            raise SystemExit(
                "Alibaba archive checksum mismatch; obtain the original archive"
            )
        records, stats = import_alibaba(args.input, args.limit)
        url = ALIBABA_URL
    else:
        records, stats = import_ember(args.input)
        url = EMBER_URL
    output = Path("datasets/processed") / f"{args.source}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest = {
        "source": args.source,
        "publisher_url": url,
        "imported_at_utc": datetime.now(UTC).isoformat(),
        "input_sha256": digest,
        "output_sha256": sha256_file(output),
        "rows": len(records),
        "statistics": stats,
        "publisher_checksum_verified": args.source == "alibaba",
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print("Output:", output)


if __name__ == "__main__":
    main()
