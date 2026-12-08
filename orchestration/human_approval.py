import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class HumanApprovalStore:
    def __init__(self, reports_dir: Path):
        self.path = Path(reports_dir) / "approvals.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def decide(
        self,
        run_id: str,
        approver: str,
        decision: str,
        reason: str,
    ) -> dict:
        decision = decision.upper()
        if decision not in {"APPROVED", "REJECTED"}:
            raise ValueError("decision doit être APPROVED ou REJECTED")
        record = {
            "run_id": run_id,
            "status": decision,
            "approver": approver,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def get(self, run_id: str) -> Optional[dict]:
        if not self.path.is_file():
            return None
        result = None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line:
                record = json.loads(line)
                if record["run_id"] == run_id:
                    result = record
        return result
