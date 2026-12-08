import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


class AuditLog:
    """Journal JSON Lines append-only pour la traçabilité du pipeline."""

    def __init__(self, run_id: str, reports_dir: Path):
        self.run_id = run_id
        self.path = Path(reports_dir) / "runs" / run_id / "audit.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        agent: str,
        event_type: str,
        action: str,
        status: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        event = {
            "event_id": str(uuid.uuid4()),
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "event_type": event_type,
            "action": action,
            "status": status,
            "reason": reason,
            "metadata": metadata or {},
        }
        line = json.dumps(event, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return event
