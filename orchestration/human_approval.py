import hashlib
import hmac
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class HumanApprovalStore:
    def __init__(self, reports_dir: Path, signing_key: str):
        if not signing_key or len(signing_key.encode("utf-8")) < 32:
            raise ValueError(
                "APPROVAL_SIGNING_KEY doit contenir au moins 32 octets."
            )
        self.path = Path(reports_dir) / "approvals.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.signing_key = signing_key.encode("utf-8")

    def _signature(self, record: dict) -> str:
        payload = {
            key: value for key, value in record.items() if key != "signature"
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hmac.new(self.signing_key, canonical, hashlib.sha256).hexdigest()

    def _verify(self, record: dict) -> bool:
        signature = record.get("signature")
        return isinstance(signature, str) and hmac.compare_digest(
            signature,
            self._signature(record),
        )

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
        record["signature"] = self._signature(record)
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
                    if not self._verify(record):
                        raise ValueError(
                            f"Signature d'approbation invalide pour l'exécution {run_id}."
                        )
                    result = record
        return result

    def list(self) -> list[dict]:
        if not self.path.is_file():
            return []
        records = []
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line:
                continue
            record = json.loads(line)
            if not self._verify(record):
                raise ValueError(
                    f"Signature d'approbation invalide à la ligne {line_number}."
                )
            records.append(record)
        return records
