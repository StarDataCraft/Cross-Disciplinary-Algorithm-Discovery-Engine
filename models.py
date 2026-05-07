from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class PaperRecord:
    title: str
    abstract: str = ""
    domain_hint: Optional[str] = None
    url: Optional[str] = None
    source: str = "manual"
    year: Optional[int] = None
    authors: List[str] = field(default_factory=list)


@dataclass
class MLAlgorithm:
    name: str
    family: str
    problem_types: List[str]
    assumptions: List[str]
    objective: str
    optimization: str
    information_flow: str
    strengths: List[str]
    weaknesses: List[str]
    extension_points: List[str]
    keywords: List[str]


@dataclass
class Mechanism:
    name: str
    domain: str
    role: str
    description: str
    transfer_operator: str
    keywords: List[str]
    source_title: str = "seed"
    evidence: str = ""
    url: Optional[str] = None


@dataclass
class TaskSpec:
    name: str
    data_type: str
    stressor: str
    metrics: List[str]
    baseline_family: List[str]
    keywords: List[str]


@dataclass
class Candidate:
    candidate_id: str
    base_algorithm: str
    base_family: str
    weakness: str
    mechanism: str
    mechanism_domain: str
    mechanism_role: str
    task: str
    transfer_operator: str
    graph_path: List[str]
    score_total: float
    score_match: float
    score_novelty: float
    score_feasibility: float
    score_diversity: float
    score_graph: float
    structured_spec: Dict[str, Any]
    novelty_queries: List[str]
    stochastic_trace: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
