from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models import Candidate, MLAlgorithm, Mechanism, TaskSpec
from library import TASKS


def stable_id(*parts: str) -> str:
    s = "||".join(parts)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def node(kind: str, name: str) -> str:
    return f"{kind}::{name}"


def text_for_ml_weakness(ml: MLAlgorithm, weakness: str) -> str:
    return " ".join([
        ml.name, ml.family, weakness, ml.objective, ml.optimization,
        ml.information_flow, " ".join(ml.assumptions), " ".join(ml.extension_points), " ".join(ml.keywords)
    ])


def text_for_mechanism(m: Mechanism) -> str:
    return " ".join([m.name, m.domain, m.role, m.description, m.transfer_operator, " ".join(m.keywords)])


def text_for_task(t: TaskSpec) -> str:
    return " ".join([t.name, t.data_type, t.stressor, " ".join(t.metrics), " ".join(t.baseline_family), " ".join(t.keywords)])


def pairwise_similarity(left: List[str], right: List[str]) -> np.ndarray:
    if not left or not right:
        return np.zeros((len(left), len(right)))
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 3), analyzer="word")
    X = vec.fit_transform(left + right)
    return cosine_similarity(X[:len(left)], X[len(left):])


def build_graph(mls: List[MLAlgorithm], mechanisms: List[Mechanism], tasks: List[TaskSpec] = TASKS) -> nx.Graph:
    g = nx.Graph()

    weakness_records = []
    for ml in mls:
        ml_node = node("ml", ml.name)
        g.add_node(ml_node, kind="ml", label=ml.name, family=ml.family, payload=asdict(ml))
        for weakness in ml.weaknesses:
            w_node = node("weakness", f"{ml.name}::{weakness}")
            g.add_node(w_node, kind="weakness", label=weakness, payload={"ml": ml.name, "weakness": weakness})
            g.add_edge(ml_node, w_node, relation="has_weakness", weight=1.0)
            weakness_records.append((ml, weakness, text_for_ml_weakness(ml, weakness), w_node))

    mech_texts = []
    for m in mechanisms:
        m_node = node("mechanism", f"{m.domain}::{m.name}::{m.role}")
        g.add_node(m_node, kind="mechanism", label=m.name, domain=m.domain, role=m.role, payload=asdict(m))
        d_node = node("domain", m.domain)
        r_node = node("role", m.role)
        g.add_node(d_node, kind="domain", label=m.domain)
        g.add_node(r_node, kind="role", label=m.role)
        g.add_edge(m_node, d_node, relation="from_domain", weight=0.8)
        g.add_edge(m_node, r_node, relation="has_role", weight=0.8)
        mech_texts.append((m, text_for_mechanism(m), m_node))

    task_texts = []
    for t in tasks:
        t_node = node("task", t.name)
        g.add_node(t_node, kind="task", label=t.name, payload=asdict(t))
        for fam in t.baseline_family:
            fam_node = node("family", fam)
            g.add_node(fam_node, kind="family", label=fam)
            g.add_edge(t_node, fam_node, relation="uses_family", weight=0.7)
        task_texts.append((t, text_for_task(t), t_node))

    # weakness-mechanism matching
    W_text = [x[2] for x in weakness_records]
    M_text = [x[1] for x in mech_texts]
    WM = pairwise_similarity(W_text, M_text)
    for i, (_, _, _, w_node) in enumerate(weakness_records):
        for j, (_, _, m_node) in enumerate(mech_texts):
            s = float(WM[i, j])
            if s >= 0.03:
                g.add_edge(w_node, m_node, relation="weakness_matches_mechanism", weight=s)

    # task matching to ML and mechanisms
    T_text = [x[1] for x in task_texts]
    TM = pairwise_similarity(T_text, M_text)
    for i, (_, _, t_node) in enumerate(task_texts):
        for j, (_, _, m_node) in enumerate(mech_texts):
            s = float(TM[i, j])
            if s >= 0.025:
                g.add_edge(t_node, m_node, relation="task_matches_mechanism", weight=s)

    for ml in mls:
        ml_node = node("ml", ml.name)
        for t in tasks:
            t_node = node("task", t.name)
            if ml.family in t.baseline_family:
                g.add_edge(ml_node, t_node, relation="algorithm_applicable_to_task", weight=0.9)
            else:
                s = lexical_overlap(set(ml.keywords + ml.problem_types), set(t.keywords + [t.name]))
                if s > 0:
                    g.add_edge(ml_node, t_node, relation="algorithm_weakly_applicable_to_task", weight=0.25 + s)

    return g


def lexical_overlap(a: set, b: set) -> float:
    A = set(" ".join(a).lower().replace("/", " ").split())
    B = set(" ".join(b).lower().replace("/", " ").split())
    if not A or not B:
        return 0.0
    return len(A & B) / max(1, len(A | B))


def weighted_random_walk(g: nx.Graph, start: str, steps: int, rng: random.Random, restart_prob: float = 0.12) -> List[str]:
    cur = start
    path = [cur]
    for _ in range(steps):
        if rng.random() < restart_prob:
            cur = start
            path.append(cur)
            continue
        neigh = list(g.neighbors(cur))
        if not neigh:
            break
        weights = np.array([g.edges[cur, n].get("weight", 0.1) for n in neigh], dtype=float)
        weights = weights / weights.sum()
        cur = neigh[int(rng.choices(range(len(neigh)), weights=weights, k=1)[0])]
        path.append(cur)
    return path


def propose_candidates(
    g: nx.Graph,
    mls: List[MLAlgorithm],
    mechanisms: List[Mechanism],
    tasks: List[TaskSpec] = TASKS,
    n: int = 100,
    seed: int | None = None,
    walk_steps: int = 8,
    diversity_memory: List[Candidate] | None = None,
) -> List[Candidate]:
    rng = random.Random(seed)
    diversity_memory = diversity_memory or []
    ml_by_name = {m.name: m for m in mls}
    mech_nodes = [x for x, d in g.nodes(data=True) if d.get("kind") == "mechanism"]
    ml_nodes = [x for x, d in g.nodes(data=True) if d.get("kind") == "ml"]
    task_by_name = {t.name: t for t in tasks}

    cands = []
    attempts = 0
    while len(cands) < n and attempts < n * 30:
        attempts += 1
        start = rng.choice(ml_nodes + mech_nodes)
        path = weighted_random_walk(g, start, walk_steps, rng)
        ml_node = first_kind(g, path, "ml") or rng.choice(ml_nodes)
        weakness_node = first_kind(g, path, "weakness")
        mech_node = first_kind(g, path, "mechanism") or rng.choice(mech_nodes)
        task_node = first_kind(g, path, "task")

        ml = ml_by_name[g.nodes[ml_node]["label"]]
        if weakness_node:
            weakness = g.nodes[weakness_node]["payload"]["weakness"]
        else:
            weakness = rng.choice(ml.weaknesses)
        mech_payload = g.nodes[mech_node]["payload"]
        mech = Mechanism(**mech_payload)
        if task_node:
            task_name = g.nodes[task_node]["label"]
            task = task_by_name.get(task_name, rng.choice(tasks))
        else:
            compatible = [t for t in tasks if ml.family in t.baseline_family]
            task = rng.choice(compatible or tasks)

        score_match = graph_relation_score(g, ml_node, weakness, mech_node, task.name)
        score_feas = feasibility_score(ml, weakness, mech, task)
        score_nov = novelty_score(ml, weakness, mech, diversity_memory + cands)
        score_div = diversity_score(ml, mech, task, diversity_memory + cands)
        score_graph = path_score(g, path)
        total = 0.28 * score_match + 0.24 * score_feas + 0.24 * score_nov + 0.16 * score_div + 0.08 * score_graph

        cid = stable_id(ml.name, weakness, mech.domain, mech.name, task.name)
        spec = minimal_spec(ml, weakness, mech, task)
        cand = Candidate(
            candidate_id=cid,
            base_algorithm=ml.name,
            base_family=ml.family,
            weakness=weakness,
            mechanism=mech.name,
            mechanism_domain=mech.domain,
            mechanism_role=mech.role,
            task=task.name,
            transfer_operator=mech.transfer_operator,
            graph_path=path,
            score_total=float(total),
            score_match=float(score_match),
            score_novelty=float(score_nov),
            score_feasibility=float(score_feas),
            score_diversity=float(score_div),
            score_graph=float(score_graph),
            structured_spec=spec,
            novelty_queries=novelty_queries(ml, weakness, mech, task),
            stochastic_trace={"seed": seed, "start_node": start, "walk_steps": walk_steps},
        )
        cands.append(cand)

    # Deduplicate by id, keep best
    best = {}
    for c in cands:
        if c.candidate_id not in best or c.score_total > best[c.candidate_id].score_total:
            best[c.candidate_id] = c
    out = sorted(best.values(), key=lambda x: x.score_total, reverse=True)
    return out


def first_kind(g: nx.Graph, path: List[str], kind: str) -> str | None:
    xs = [p for p in path if g.nodes[p].get("kind") == kind]
    return xs[0] if xs else None


def graph_relation_score(g: nx.Graph, ml_node: str, weakness: str, mech_node: str, task_name: str) -> float:
    score = 0.0
    # Use best edge between matching weakness node and mechanism
    for nbr in g.neighbors(ml_node):
        if g.nodes[nbr].get("kind") == "weakness" and g.nodes[nbr].get("payload", {}).get("weakness") == weakness:
            if g.has_edge(nbr, mech_node):
                score += min(0.5, g.edges[nbr, mech_node].get("weight", 0.0) * 2.0)
    t_node = node("task", task_name)
    if g.has_edge(ml_node, t_node):
        score += 0.25 * g.edges[ml_node, t_node].get("weight", 0.0)
    if g.has_edge(mech_node, t_node):
        score += 0.25 * min(1.0, g.edges[mech_node, t_node].get("weight", 0.0) * 2)
    return float(min(1.0, score))


def feasibility_score(ml: MLAlgorithm, weakness: str, mech: Mechanism, task: TaskSpec) -> float:
    base = 0.45
    text = " ".join([weakness, mech.transfer_operator, mech.role, " ".join(ml.extension_points), task.name]).lower()
    if any(k in text for k in ["weight", "threshold", "update", "regular", "routing", "assignment", "distance", "state", "memory", "kernel"]):
        base += 0.25
    if ml.family in task.baseline_family:
        base += 0.15
    if mech.role in ["feedback_regulation", "adaptive_memory", "diversity_pressure", "regime_shift", "uncertainty_reduction", "error_feedback"]:
        base += 0.15
    return float(min(1.0, base))


def novelty_score(ml: MLAlgorithm, weakness: str, mech: Mechanism, previous: List[Candidate]) -> float:
    current = {ml.name, ml.family, weakness, mech.name, mech.domain, mech.role}
    if not previous:
        return 0.9
    max_sim = 0.0
    for p in previous:
        other = {p.base_algorithm, p.base_family, p.weakness, p.mechanism, p.mechanism_domain, p.mechanism_role}
        sim = len(current & other) / max(1, len(current | other))
        max_sim = max(max_sim, sim)
    return float(max(0.05, 1.0 - max_sim))


def diversity_score(ml: MLAlgorithm, mech: Mechanism, task: TaskSpec, previous: List[Candidate]) -> float:
    if not previous:
        return 1.0
    same_algo = sum(p.base_algorithm == ml.name for p in previous) / len(previous)
    same_domain = sum(p.mechanism_domain == mech.domain for p in previous) / len(previous)
    same_task = sum(p.task == task.name for p in previous) / len(previous)
    return float(max(0.0, 1.0 - 0.45 * same_algo - 0.35 * same_domain - 0.20 * same_task))


def path_score(g: nx.Graph, path: List[str]) -> float:
    if len(path) < 2:
        return 0.0
    weights = []
    for a, b in zip(path[:-1], path[1:]):
        if g.has_edge(a, b):
            weights.append(g.edges[a, b].get("weight", 0.0))
    if not weights:
        return 0.0
    kinds = {g.nodes[p].get("kind") for p in path}
    kind_bonus = min(1.0, len(kinds) / 5.0)
    return float(0.7 * np.mean(weights) + 0.3 * kind_bonus)


def minimal_spec(ml: MLAlgorithm, weakness: str, mech: Mechanism, task: TaskSpec) -> Dict[str, Any]:
    # Intentionally weak-template: mostly structured fields, not generated prose.
    return {
        "base_algorithm": ml.name,
        "target_task": task.name,
        "problem_stressor": task.stressor,
        "observed_weakness": weakness,
        "external_mechanism": {
            "name": mech.name,
            "domain": mech.domain,
            "role": mech.role,
            "transfer_operator": mech.transfer_operator,
        },
        "modification_slots": choose_slots(ml, mech),
        "objective_delta": objective_delta(mech),
        "state_variables": state_variables(mech),
        "evaluation": {
            "baselines": [ml.name, f"ablated {ml.name} with random mechanism signal", f"standard strong {ml.family} baseline"],
            "metrics": task.metrics,
            "stress_test": task.stressor,
            "success_rule": "must improve a primary metric and one robustness/stability metric under matched compute or matched model count",
        },
        "ablation_plan": [
            "base algorithm only",
            "base + fixed mechanism signal",
            "base + shuffled/random mechanism signal",
            "full mechanism-coupled variant",
        ],
    }


def choose_slots(ml: MLAlgorithm, mech: Mechanism) -> List[str]:
    role_map = {
        "feedback_regulation": ["regularization", "update speed", "threshold", "learner weight"],
        "adaptive_memory": ["specialist activation", "prototype cache", "failure memory", "prior reuse"],
        "diversity_pressure": ["assignment", "ensemble diversity", "prototype separation", "feature subset pressure"],
        "regime_shift": ["mode switch", "update schedule", "tree/cluster reset", "drift gate"],
        "uncertainty_reduction": ["sample selection", "feature selection", "query policy", "active update"],
        "state_identifiability": ["latent state", "representation constraint", "state reconstruction", "observability penalty"],
        "error_feedback": ["residual state", "routing", "boosting residual", "correction module"],
        "incentive_alignment": ["submodel reward", "vote weighting", "uncertainty report", "redundancy penalty"],
    }
    slots = role_map.get(mech.role, ["constraint", "state", "update rule"])
    return [s for s in slots if any(tok in " ".join(ml.extension_points).lower() + " " + ml.objective.lower() for tok in s.split())] or slots[:2]


def objective_delta(mech: Mechanism) -> str:
    if mech.role == "feedback_regulation":
        return "add dynamic coefficient lambda_t driven by deviation from a stability band"
    if mech.role == "adaptive_memory":
        return "add memory-activated specialist mixture or prior reuse term"
    if mech.role == "diversity_pressure":
        return "add non-redundancy penalty between learners/prototypes/features"
    if mech.role == "regime_shift":
        return "add regime statistic and piecewise update rule"
    if mech.role == "uncertainty_reduction":
        return "add expected information gain or uncertainty reduction acquisition score"
    if mech.role == "state_identifiability":
        return "add reconstruction/observability penalty for hidden states or representations"
    if mech.role == "error_feedback":
        return "promote residuals from scalar loss to stateful correction signal"
    if mech.role == "incentive_alignment":
        return "add proper-scoring and redundancy penalties for submodel reports"
    return "add mechanism-derived regularizer or state variable"


def state_variables(mech: Mechanism) -> List[str]:
    if mech.role == "feedback_regulation":
        return ["deviation_t", "lambda_t", "stability_band"]
    if mech.role == "adaptive_memory":
        return ["failure_signature", "memory_similarity", "specialist_weight"]
    if mech.role == "diversity_pressure":
        return ["component_similarity", "niche_assignment", "diversity_penalty"]
    if mech.role == "regime_shift":
        return ["regime_score", "critical_threshold", "update_mode"]
    if mech.role == "uncertainty_reduction":
        return ["predictive_uncertainty", "expected_information_gain", "query_score"]
    if mech.role == "state_identifiability":
        return ["latent_state", "observation_reconstruction", "observability_score"]
    if mech.role == "error_feedback":
        return ["residual_t", "residual_memory", "correction_state"]
    if mech.role == "incentive_alignment":
        return ["submodel_report", "truthfulness_score", "redundancy_penalty"]
    return ["mechanism_state", "constraint_score"]


def novelty_queries(ml: MLAlgorithm, weakness: str, mech: Mechanism, task: TaskSpec) -> List[str]:
    return [
        f'"{mech.name}" "{ml.name}" machine learning',
        f'"{mech.role}" "{ml.name}" algorithm',
        f'"{ml.name}" "{weakness}" "{mech.name}"',
        f'"{task.name}" "{mech.name}"',
        f'"{mech.domain}" "{ml.family}" learning algorithm',
    ]
