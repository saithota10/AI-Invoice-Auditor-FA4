import json
from pathlib import Path

from invoice_auditor.config import INVOICES_DIR
from invoice_auditor.models import EmailMeta


def _resolve_attachment(target: Path, attachment: str) -> Path | None:
    attachment_path = target / attachment
    if attachment_path.exists():
        return attachment_path

    stem = Path(attachment).stem
    for candidate in sorted(target.glob(f"{stem}.*")):
        if candidate.suffix != ".json":
            return candidate

    return None


def watch_invoices(invoices_dir: str = "") -> list[dict]:
    """Monitors file system for invoice files and their metadata."""
    target = Path(invoices_dir) if invoices_dir else INVOICES_DIR
    results: list[dict] = []
    seen_files: set[str] = set()

    for meta_file in sorted(target.glob("*.meta.json")):
        with open(meta_file) as f:
            meta = EmailMeta(**json.load(f))

        for attachment in meta.attachments:
            attachment_path = _resolve_attachment(target, attachment)
            if attachment_path:
                seen_files.add(attachment_path.name)
                results.append(
                    {
                        "file": str(attachment_path),
                        "filename": attachment_path.name,
                        "sender": meta.sender,
                        "subject": meta.subject,
                        "received": meta.received_timestamp,
                        "language": meta.language,
                    }
                )

    for orphan in sorted(target.glob("*")):
        if orphan.suffix.lower() not in {".pdf", ".doc", ".docx", ".png", ".jpg", ".jpeg", ".tiff", ".bmp"}:
            continue
        if orphan.name in seen_files:
            continue

        results.append(
            {
                "file": str(orphan),
                "filename": orphan.name,
                "sender": "unknown",
                "subject": f"Discovered file: {orphan.name}",
                "received": "",
                "language": "unknown",
            }
        )

    return results
