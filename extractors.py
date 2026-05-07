from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from models import Mechanism, PaperRecord
from library import SEED_MECHANISMS

DOMAIN_KEYWORDS = {
    "machine_learning": ["learning", "model", "gradient", "classifier", "regression", "clustering", "representation", "optimization", "generalization", "loss"],
    "biology": ["evolution", "cell", "gene", "adaptation", "homeostasis", "immune", "ecology", "metabolism", "selection"],
    "neuroscience": ["brain", "neuron", "synaptic", "predictive coding", "memory", "attention", "cortex", "plasticity", "dopamine"],
    "physics": ["energy", "entropy", "phase transition", "hamiltonian", "field", "equilibrium", "symmetry", "criticality"],
    "economics": ["market", "incentive", "game", "utility", "auction", "equilibrium", "agent", "mechanism design"],
    "control_theory": ["control", "feedback", "stability", "observability", "state space", "kalman", "mpc", "robust"],
    "cognitive_science": ["cognition", "perception", "attention", "active inference", "prediction error", "belief", "bounded rationality"],
    "complex_systems": ["network", "emergence", "self-organized", "cascade", "criticality", "nonlinear", "adaptive system"],
    "mathematics": ["theorem", "proof", "manifold", "operator", "topology", "graph", "bound", "geometry"],
}

ROLE_KEYWORDS = {
    "feedback_regulation": ["feedback", "regulate", "stability", "homeostasis", "control", "robust"],
    "adaptive_memory": ["memory", "past", "history", "retention", "recall", "experience"],
    "diversity_pressure": ["diversity", "competition", "niche", "selection", "population", "specialization"],
    "regime_shift": ["phase transition", "critical", "abrupt", "regime", "threshold", "switch"],
    "uncertainty_reduction": ["uncertainty", "belief", "posterior", "active inference", "information gain", "entropy"],
    "state_identifiability": ["observable", "observability", "state", "latent", "hidden", "identifiability"],
    "error_feedback": ["prediction error", "residual", "predictive coding", "surprise", "error"],
    "incentive_alignment": ["incentive", "truthful", "mechanism design", "utility", "agent", "game"],
}

TRANSFER_BY_ROLE = {
    "feedback_regulation": "regulate weights, thresholds, update speeds, or regularization from measured deviation",
    "adaptive_memory": "store recurring error/failure signatures and reactivate specialized components",
    "diversity_pressure": "force non-redundant learners, clusters, prototypes, features, or rules",
    "regime_shift": "detect critical thresholds and switch between conservative and adaptive update modes",
    "uncertainty_reduction": "select data, features, or actions by expected uncertainty reduction",
    "state_identifiability": "penalize latent states or representations that cannot explain observable dynamics",
    "error_feedback": "make residual/error structure part of routing, state, or update dynamics",
    "incentive_alignment": "reward submodels for truthful uncertainty and useful non-redundant contribution",
    "general_mechanism": "convert the mechanism into a constraint, state variable, update rule, or regularizer",
}

KNOWN_MECHANISMS = [m.name for m in SEED_MECHANISMS] + [
    "feedback", "adaptation", "selection", "equilibrium", "plasticity", "attention",
    "memory", "uncertainty", "entropy", "energy landscape", "causality",
    "belief update", "prediction error", "competition", "self organization",
]


def classify_domain(text: str, hint: str | None = None) -> str:
    if hint:
        h = hint.lower().replace("-", "_")
        if "cs" in h or "stat.ml" in h or "machine" in h:
            return "machine_learning"
        if "bio" in h:
            return "biology"
        if "neuro" in h:
            return "neuroscience"
        if "econ" in h:
            return "economics"
        if "phys" in h:
            return "physics"
        if "control" in h:
            return "control_theory"
    low = text.lower()
    scores = {d: sum(k in low for k in ks) for d, ks in DOMAIN_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "unknown"


def infer_role(text: str) -> str:
    low = text.lower()
    scores = {r: sum(k in low for k in ks) for r, ks in ROLE_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general_mechanism"


def keyphrases_tfidf(papers: List[PaperRecord], top_k: int = 12) -> Dict[str, List[str]]:
    docs = [(p.title + ". " + p.abstract).strip() for p in papers]
    if not docs:
        return {}
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 3),
        min_df=1,
        max_features=5000,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
    )
    X = vectorizer.fit_transform(docs)
    terms = np.array(vectorizer.get_feature_names_out())
    out = {}
    for idx, p in enumerate(papers):
        row = X[idx].toarray().ravel()
        top = row.argsort()[::-1][:top_k]
        out[p.title] = [terms[i] for i in top if row[i] > 0]
    return out


def extract_mechanisms(papers: List[PaperRecord], include_seed: bool = True) -> List[Mechanism]:
    phrases_by_title = keyphrases_tfidf(papers)
    mechanisms: List[Mechanism] = []

    for p in papers:
        text = f"{p.title}. {p.abstract}"
        domain = classify_domain(text, p.domain_hint)
        role = infer_role(text)
        low = text.lower()
        found = []
        for m in KNOWN_MECHANISMS:
            if m in low:
                found.append(m)
        found.extend(phrases_by_title.get(p.title, [])[:5])
        for f in found:
            f_clean = re.sub(r"\s+", " ", f.strip().lower())
            if len(f_clean) < 3:
                continue
            desc = first_sentence_containing(text, f_clean) or text[:350]
            mechanisms.append(
                Mechanism(
                    name=f_clean,
                    domain=domain,
                    role=role,
                    description=desc[:400],
                    transfer_operator=TRANSFER_BY_ROLE.get(role, TRANSFER_BY_ROLE["general_mechanism"]),
                    keywords=list(set(f_clean.split() + phrases_by_title.get(p.title, [])[:8])),
                    source_title=p.title,
                    evidence=desc[:500],
                    url=p.url,
                )
            )

    if include_seed:
        mechanisms.extend(SEED_MECHANISMS)
    return dedupe_mechanisms(mechanisms)


def first_sentence_containing(text: str, phrase: str) -> str | None:
    for s in re.split(r"(?<=[.!?])\s+", text):
        if phrase.lower() in s.lower():
            return s.strip()
    return None


def dedupe_mechanisms(items: List[Mechanism]) -> List[Mechanism]:
    seen = set()
    out = []
    for m in items:
        key = (m.name.lower(), m.domain, m.role)
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
    return out
