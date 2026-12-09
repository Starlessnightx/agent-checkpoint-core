from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class Serializable:
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolCall(Serializable):
    call_id: str
    tool: str
    command: str
    order: int = 0


@dataclass
class Observation(Serializable):
    call_id: str
    returncode: Optional[int]
    text: str
    summary: str
    message_index: int
    raw_length: int = 0
    media: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Step(Serializable):
    step_id: int
    message_index: int
    assistant_text: str
    tool_calls: List[ToolCall]
    observations: List[Observation]
    read_paths: List[str] = field(default_factory=list)
    write_paths: List[str] = field(default_factory=list)
    exec_paths: List[str] = field(default_factory=list)
    unknown_access: List[str] = field(default_factory=list)
    error_tags: List[str] = field(default_factory=list)
    step_summary: str = ""
    timestamp: Optional[str] = None


@dataclass
class Segment(Serializable):
    start_step: int
    end_step: int
    goal: str
    key_artifacts: List[str] = field(default_factory=list)
    short_summary: str = ""
    fallback: bool = False
    core_decision: str = ""
    screen_status: str = "not_scanned"
    screen_evidence_step_ids: List[int] = field(default_factory=list)


@dataclass
class Edge(Serializable):
    src: int
    dst: int
    kind: str
    evidence: str
    provenance: str


@dataclass
class Graph(Serializable):
    nodes: List[Dict[str, int]]
    edges: List[Edge]


@dataclass
class Anchor(Serializable):
    anchor_id: str
    anchor_step_id: int
    signal: str
    evidence_step_ids: List[int]
    evidence_text: str
    origin: str = "rule"
    status: str = "unresolved_at_detection"
    confidence: str = "high"

