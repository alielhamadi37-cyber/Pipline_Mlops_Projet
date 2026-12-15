import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class PipelineState:
    run_id: str
    status: str = "CREATED"
    dataset_id: Optional[str] = None
    dataset_sha256: Optional[str] = None
    storage_key: Optional[str] = None
    current_agent: Optional[str] = None
    completed_agents: List[str] = field(default_factory=list)
    agent_statuses: Dict[str, str] = field(default_factory=dict)
    failed_agent: Optional[str] = None
    model_version: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    quality_gate_status: str = "PENDING"
    approval_status: str = "NOT_REQUESTED"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    errors: List[str] = field(default_factory=list)

    def transition(self, status: str, agent: Optional[str] = None) -> "PipelineState":
        allowed = {
            "CREATED": {"RUNNING", "FAILED"},
            "RUNNING": {"VALIDATING", "COMPLETED", "FAILED", "BLOCKED"},
            "VALIDATING": {"PENDING_APPROVAL", "APPROVED", "COMPLETED", "FAILED", "BLOCKED"},
            "PENDING_APPROVAL": {"APPROVED", "REJECTED", "FAILED", "BLOCKED"},
            "APPROVED": {"COMPLETED", "FAILED", "BLOCKED"},
            "REJECTED": {"COMPLETED", "FAILED", "BLOCKED"},
        }
        if status not in allowed.get(self.status, set()) and status != self.status:
            raise ValueError(f"Transition d'état invalide: {self.status} -> {status}")
        self.status = status
        if agent:
            self.current_agent = agent
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return self

    def mark_completed(self, agent: str) -> None:
        if agent not in self.completed_agents:
            self.completed_agents.append(agent)
        self.current_agent = None
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def set_agent_status(self, agent: str, status: str) -> None:
        self.agent_statuses[agent] = status
        self.current_agent = agent if status == "IN_PROGRESS" else None
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def mark_failed(self, agent: str, error: str) -> None:
        self.failed_agent = agent
        self.errors.append(error)
        self.agent_statuses[agent] = "FAILED"
        if self.status not in {"FAILED", "BLOCKED", "COMPLETED", "PENDING_APPROVAL"}:
            self.transition("FAILED", agent)
        else:
            self.current_agent = agent
            self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, payload: Dict) -> "PipelineState":
        return cls(**payload)

    @classmethod
    def load(cls, run_id: str, reports_dir: Path) -> "PipelineState":
        path = cls.state_path(run_id, reports_dir)
        if not path.is_file():
            raise FileNotFoundError(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def state_path(run_id: str, reports_dir: Path) -> Path:
        return Path(reports_dir) / "runs" / run_id / "state.json"

    def save(self, reports_dir: Path) -> Path:
        path = self.state_path(self.run_id, reports_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(self.to_json(), encoding="utf-8")
        temporary.replace(path)
        return path
