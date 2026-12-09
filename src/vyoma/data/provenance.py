"""Dataset catalogue, license gate and data cards (spec 5.3, 5.5).

The catalogue is metadata only; VYOMA never downloads or redistributes datasets. ``verified`` stays
False until a human has read the upstream license text on the download date: the license strings in the
shipped manifest are copied from the project specification and are NOT independently verified here.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from vyoma.core.errors import VyomaError
from vyoma.core.security import validate_identifier

ORIGINS = ("REAL", "PROXY", "SYNTHETIC", "BENCHMARK")
PURPOSES = ("research", "commercial", "redistribute", "derivative")


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass
class DatasetEntry:
    dataset_id: str
    name: str
    origin: str  # REAL | PROXY | SYNTHETIC | BENCHMARK
    source_url: str = ""
    publisher: str = ""
    license: str = "UNKNOWN"
    version: str = ""
    download_date: str = ""
    sha256: str = ""
    redistribution_allowed: bool = False
    commercial_use_allowed: bool = False
    share_alike: bool = False
    verified: bool = False  # human verified upstream license text at download time
    geography: str = ""
    allowed_claims: str = ""
    forbidden_uses: list[str] = field(default_factory=list)
    notes: str = ""

    def validate(self) -> None:
        validate_identifier(self.dataset_id, "dataset_id")
        if self.origin not in ORIGINS:
            raise VyomaError("INVALID_INPUT", f"origin must be one of {ORIGINS}")


def assert_use_allowed(entry: DatasetEntry, purpose: str) -> None:
    """License gate. Refuses unverified-license commercial/redistribution use and any unknown license."""
    if purpose not in PURPOSES:
        raise VyomaError("INVALID_INPUT", f"purpose must be one of {PURPOSES}")
    if entry.origin == "SYNTHETIC":
        return
    if entry.license == "UNKNOWN":
        raise VyomaError("FORBIDDEN", f"{entry.dataset_id}: license unknown; record it before use")
    if purpose in ("commercial", "derivative") and not entry.commercial_use_allowed:
        raise VyomaError("FORBIDDEN", f"{entry.dataset_id}: license ({entry.license}) does not allow commercial use")
    if purpose == "redistribute" and not entry.redistribution_allowed:
        raise VyomaError("FORBIDDEN", f"{entry.dataset_id}: redistribution not allowed")
    if purpose in ("commercial", "redistribute") and not entry.verified:
        raise VyomaError("FORBIDDEN", f"{entry.dataset_id}: license not yet human-verified")


class DatasetCatalog:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.entries: dict[str, DatasetEntry] = {}
        if self.path.exists():
            raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
            for item in raw.get("datasets", []):
                e = DatasetEntry(**item)
                e.validate()
                self.entries[e.dataset_id] = e

    def get(self, dataset_id: str) -> DatasetEntry:
        if dataset_id not in self.entries:
            raise VyomaError("NOT_FOUND", f"dataset {dataset_id!r} is not in the catalogue")
        return self.entries[dataset_id]

    def add(self, entry: DatasetEntry) -> None:
        entry.validate()
        self.entries[entry.dataset_id] = entry

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(yaml.safe_dump({"datasets": [asdict(e) for e in self.entries.values()]}, sort_keys=False), encoding="utf-8")

    def verify_checksum(self, dataset_id: str, file_path: Path | str) -> bool:
        e = self.get(dataset_id)
        if not e.sha256:
            raise VyomaError("INTEGRITY_ERROR", f"{dataset_id}: no checksum recorded")
        return sha256_file(file_path) == e.sha256


def data_card_markdown(entry: DatasetEntry, profile: dict[str, Any] | None = None, split_info: dict[str, Any] | None = None) -> str:
    """Render the spec 5.5 data card fields as Markdown."""
    prof = profile or {}
    lines = [
        f"# Data card: {entry.name} (`{entry.dataset_id}`)", "",
        f"* **Origin class:** {entry.origin}", f"* **Source / publisher:** {entry.source_url or 'n/a'} / {entry.publisher or 'n/a'}",
        f"* **License (as recorded):** {entry.license} - human verified: **{entry.verified}**",
        f"* **Version / download date / sha256:** {entry.version or 'n/a'} / {entry.download_date or 'n/a'} / `{entry.sha256 or 'n/a'}`",
        f"* **Geography:** {entry.geography or 'n/a'}",
        f"* **Redistribution / commercial / share-alike:** {entry.redistribution_allowed} / {entry.commercial_use_allowed} / {entry.share_alike}",
        f"* **Allowed claims:** {entry.allowed_claims or 'n/a'}",
        f"* **Forbidden uses:** {', '.join(entry.forbidden_uses) or 'none recorded'}", "",
    ]
    if prof:
        lines += ["## Profile", "", "```json", yaml.safe_dump(prof, sort_keys=False), "```", ""]
    if split_info:
        lines += ["## Split / leakage", "", "```json", yaml.safe_dump(split_info, sort_keys=False), "```", ""]
    if entry.notes:
        lines += ["## Notes", "", entry.notes, ""]
    return "\n".join(lines)
