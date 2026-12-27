"""Document and image evidence checks.

These checks produce indicators only. They do not prove that a file is forged
or AI-generated.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".pdf", ".txt", ".csv"}
MAX_FILE_BYTES = 10 * 1024 * 1024


@dataclass
class DocumentFinding:
    indicator: str
    detail: str
    severity: str = "medium"


@dataclass
class DocumentAssessment:
    document_score: float
    findings: list[DocumentFinding] = field(default_factory=list)
    file_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentIntelligence:
    """Hash, metadata, and duplicate checks for uploaded claim evidence."""

    def __init__(self) -> None:
        self.seen_hashes: dict[str, str] = {}

    def assess_file(self, path: str | Path, claim_id: str | None = None) -> DocumentAssessment:
        file_path = Path(path)
        findings: list[DocumentFinding] = []
        if not file_path.exists():
            return DocumentAssessment(0.4, [DocumentFinding("missing_file", f"{file_path} was not found", "high")])
        if file_path.suffix.lower() not in ALLOWED_SUFFIXES:
            findings.append(
                DocumentFinding("unsupported_type", f"Unsupported file type {file_path.suffix}", "medium")
            )
        size = file_path.stat().st_size
        if size > MAX_FILE_BYTES:
            findings.append(DocumentFinding("file_too_large", f"File size {size} exceeds limit", "high"))
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        previous = self.seen_hashes.get(digest)
        if previous and previous != (claim_id or file_path.name):
            findings.append(
                DocumentFinding(
                    "duplicate_evidence",
                    f"Identical file hash already submitted for {previous}",
                    "high",
                )
            )
        self.seen_hashes[digest] = claim_id or file_path.name

        metadata: dict[str, Any] = {"size_bytes": size, "suffix": file_path.suffix.lower()}
        if file_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            metadata.update(self._image_metadata(file_path, findings))

        score = min(1.0, 0.25 * len(findings) + (0.35 if any(item.severity == "high" for item in findings) else 0.0))
        return DocumentAssessment(score, findings, digest, metadata)

    def _image_metadata(self, path: Path, findings: list[DocumentFinding]) -> dict[str, Any]:
        try:
            with Image.open(path) as image:
                exif = image.getexif()
                metadata = {
                    "format": image.format,
                    "size": image.size,
                    "mode": image.mode,
                    "has_exif": bool(exif),
                }
                if not exif:
                    findings.append(
                        DocumentFinding(
                            "missing_exif",
                            "Image has no EXIF metadata. This is common after messaging apps recompress files and is not proof of editing.",
                            "low",
                        )
                    )
                software = exif.get(305) if exif else None
                if software:
                    metadata["software"] = str(software)
                    findings.append(
                        DocumentFinding(
                            "editing_software_tag",
                            f"Image metadata lists software '{software}'. Treat as an indicator for human review.",
                            "medium",
                        )
                    )
                return metadata
        except (UnidentifiedImageError, OSError) as exc:
            findings.append(DocumentFinding("unreadable_image", str(exc), "high"))
            return {"readable": False}
