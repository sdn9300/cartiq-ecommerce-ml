"""Generate and verify Bronze-layer file manifests with SHA-256 checksums."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class FileManifestEntry:
    """Metadata record for a single raw source file."""

    file_name: str
    relative_path: str
    size_bytes: int
    sha256: str
    row_count_excluding_header: int | None


def compute_sha256(file_path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest for a file without loading it into memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _count_csv_rows(file_path: Path) -> int:
    """Count non-empty data rows in a CSV file excluding the header line."""
    import csv

    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return 0
        return sum(1 for row in reader if row)


def build_bronze_manifest(
    raw_dir: Path,
    output_path: Path | None = None,
    file_paths: Iterable[Path] | None = None,
    include_row_counts: bool = True,
) -> dict:
    """Build a manifest dictionary for CSV files in ``raw_dir`` (or explicit ``file_paths``)."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    targets = sorted(file_paths) if file_paths is not None else sorted(raw_dir.glob("*.csv"))
    entries: list[dict] = []
    for csv_path in targets:
        try:
            rel_path = csv_path.relative_to(raw_dir).as_posix()
        except ValueError:
            rel_path = csv_path.name
        entry = FileManifestEntry(
            file_name=csv_path.name,
            relative_path=rel_path,
            size_bytes=csv_path.stat().st_size,
            sha256=compute_sha256(csv_path),
            row_count_excluding_header=_count_csv_rows(csv_path) if include_row_counts else None,
        )
        entries.append(asdict(entry))

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_directory": raw_dir.as_posix(),
        "dataset": "Coveo SIGIR eCommerce Challenge 2021",
        "files": entries,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    sample_dir = project_root / "data" / "raw" / "sample"
    manifest_out = project_root / "data" / "raw" / "sample_manifest.json"
    result = build_bronze_manifest(sample_dir, manifest_out)
    print(json.dumps(result, indent=2))
