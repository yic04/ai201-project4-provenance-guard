"""In-memory decision store + persistent structured audit log.

Decisions are keyed by content_id (in-memory, for the running process). The
audit log is an append-only JSON-lines file (one JSON object per line) so every
attribution decision — and, from M5, every appeal — is captured durably and can
be surfaced via GET /log. See planning.md Flow 1 / Flow 2.
"""

import json
import os
import uuid
from datetime import datetime, timezone

AUDIT_LOG_PATH = os.path.join(os.path.dirname(__file__), "audit_log.jsonl")

_decisions: dict[str, dict] = {}   # content_id -> decision record (+ raw text)
_audit_log: list[dict] = []        # append-only, chronological


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _load() -> None:
    """Load any existing audit log into memory on startup."""
    if not os.path.exists(AUDIT_LOG_PATH):
        return
    with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                _audit_log.append(json.loads(line))


def _persist(entry: dict) -> None:
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def new_content_id() -> str:
    return "c_" + uuid.uuid4().hex[:10]


def append_audit(entry: dict) -> dict:
    """Append a structured entry to the audit log (memory + disk)."""
    _audit_log.append(entry)
    _persist(entry)
    return entry


def save_decision(record: dict, text: str) -> dict:
    """Store a decision and write its structured audit entry. Returns the entry.

    `text` is retained in-memory for later human review of appeals but is not
    written to the audit log or returned in API responses.
    """
    _decisions[record["content_id"]] = {**record, "text": text}
    signals = record.get("signals", {})
    agg = record.get("aggregation", {})
    entry = {
        "content_id": record["content_id"],
        "creator_id": record.get("creator_id"),
        "timestamp": _now_iso(),
        "attribution": record["attribution"],
        "confidence": record["confidence"],
        "p_ai": record.get("p_ai"),
        "llm_score": signals.get("llm", {}).get("score"),
        "llm_abstained": signals.get("llm", {}).get("abstain"),
        "stylometry_score": signals.get("stylometry", {}).get("score"),
        "stylometry_abstained": signals.get("stylometry", {}).get("abstain"),
        "agreement": agg.get("agreement"),
        "active_signals": agg.get("active_signals"),
        "status": record["status"],
        "type": "decision",
    }
    return append_audit(entry)


def get_decision(content_id: str) -> dict | None:
    return _decisions.get(content_id)


def update_status(content_id: str, status: str) -> dict | None:
    decision = _decisions.get(content_id)
    if decision is not None:
        decision["status"] = status
    return decision


def log_appeal(content_id: str, creator_id, reasoning: str, original: dict) -> dict:
    """Append an appeal to the audit log, linked to the original decision (which
    is never overwritten). Status flips to under_review."""
    entry = {
        "content_id": content_id,
        "creator_id": creator_id,
        "timestamp": _now_iso(),
        "appeal_reasoning": reasoning,
        "original_attribution": original.get("attribution"),
        "original_confidence": original.get("confidence"),
        "status": "under_review",
        "type": "appeal",
    }
    return append_audit(entry)


def audit_log(limit: int | None = None) -> list[dict]:
    """Return audit entries, newest first (optionally limited)."""
    entries = list(reversed(_audit_log))
    if limit is not None:
        entries = entries[:limit]
    return entries


_load()
