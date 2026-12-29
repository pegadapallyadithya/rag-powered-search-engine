"""Upload validation + workspace isolation helpers.

Security scope (honest): this validates that uploads really are PDFs,
enforces size/count limits, sanitises file names, and derives a
per-workspace ChromaDB collection so different users'/workspaces'
documents never mix. It is NOT authentication: anyone who can open the
app and type a workspace ID can open that workspace. For real multi-user
deployment put the app behind your platform's login and pass the
authenticated user ID as WORKSPACE_ID (see README, Docker section).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_PDF_MAGIC = b"%PDF-"
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._ ()\-]+")
_WORKSPACE_OK = re.compile(r"[^a-z0-9_\-]+")


@dataclass
class ValidatedUpload:
    name: str          # sanitised file name, safe to store/display
    data: bytes
    sha256: str


def sanitise_filename(name: str) -> str:
    """Strip paths/control chars; 'a/b/../../evil.pdf' -> 'evil.pdf'."""
    base = (name or "document.pdf").replace("\\", "/").split("/")[-1]
    base = _UNSAFE_NAME.sub("_", base).strip(" .")
    if not base:
        base = "document.pdf"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[:120]


def validate_upload(name: str, data: bytes, max_bytes: int) -> ValidatedUpload:
    """Validate ONE upload. Raises ValueError with a user-safe reason."""
    safe_name = sanitise_filename(name)
    if not (name or "").lower().endswith(".pdf"):
        raise ValueError(f"{safe_name}: only PDF files are accepted.")
    if not data:
        raise ValueError(f"{safe_name}: file is empty.")
    if max_bytes > 0 and len(data) > max_bytes:
        raise ValueError(
            f"{safe_name}: {len(data) / 1_048_576:.1f} MB exceeds the "
            f"{max_bytes / 1_048_576:.0f} MB upload limit.")
    # Real PDFs carry %PDF- at the start (spec allows a small junk
    # prefix, so search the first 1 KB). A renamed .exe/.zip fails here
    # even though its name ends in .pdf.
    if _PDF_MAGIC not in data[:1024]:
        raise ValueError(
            f"{safe_name}: file content is not a PDF (header check failed).")
    return ValidatedUpload(name=safe_name, data=data,
                           sha256=hashlib.sha256(data).hexdigest())


def validate_uploads(files: list[tuple[str, bytes]], max_bytes: int,
                     max_files: int, max_total_bytes: int
                     ) -> tuple[list[ValidatedUpload], list[str]]:
    """Validate a batch. Returns (accepted, error messages).

    One bad file never blocks the rest. Identical files in the same
    batch are accepted once; the duplicate is reported, not re-indexed.
    """
    accepted: list[ValidatedUpload] = []
    errors: list[str] = []
    if max_files > 0 and len(files) > max_files:
        errors.append(
            f"Too many files: {len(files)} selected, limit is {max_files}. "
            "Only the first files were processed.")
        files = files[:max_files]
    seen_hashes: set[str] = set()
    total = 0
    for name, data in files:
        try:
            upload = validate_upload(name, data, max_bytes)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if upload.sha256 in seen_hashes:
            errors.append(f"{upload.name}: duplicate of another selected "
                          "file; skipped.")
            continue
        if max_total_bytes > 0 and total + len(upload.data) > max_total_bytes:
            errors.append(
                f"{upload.name}: batch size limit "
                f"({max_total_bytes / 1_048_576:.0f} MB) reached; skipped.")
            continue
        seen_hashes.add(upload.sha256)
        total += len(upload.data)
        accepted.append(upload)
    return accepted, errors


def workspace_collection_name(base_collection: str, workspace_id: str) -> str:
    """ChromaDB collection name isolating one workspace.

    'documents' + 'adithya' -> 'documents__adithya-<hash8>'. The hash
    suffix prevents collisions after sanitising ('a b' vs 'a_b'), and
    the default workspace keeps the original collection name so existing
    local indexes keep working.
    """
    workspace = (workspace_id or "default").strip().lower()
    if workspace in ("", "default"):
        return base_collection
    slug = _WORKSPACE_OK.sub("_", workspace).strip("_-")[:32] or "ws"
    digest = hashlib.sha256(workspace.encode("utf-8")).hexdigest()[:8]
    name = f"{base_collection}__{slug}-{digest}"
    return name[:63].strip("_-")  # ChromaDB collection-name limit
