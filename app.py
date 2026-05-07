from __future__ import annotations

import json
import time
from dataclasses import asdict

import pandas as pd
import streamlit as st

from extractors import extract_mechanisms
from fusion import build_graph, propose_candidates
from io_utils import call_research_api, parse_papers
from library import ML_ALGORITHMS, SEED_MECHANISMS, TASKS
from models import PaperRecord
from paper_fetchers import build_cross_domain_queries, fetch_from_sources

st.set_page_config(
    page_title="Cross-Disciplinary Algorithm Discovery Engine",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Cross-Disciplinary Algorithm Discovery Engine")
st.caption("No-LLM, graph-based, stochastic discovery system for traditional ML × cross-disciplinary mechanisms")

DOMAIN_OPTIONS = [
    "biology", "neuroscience", "physics", "control theory", "economics", "cognitive science",
    "complex systems", "ecology", "immunology", "evolution", "information theory", "network science",
]
ML_FOCUS_OPTIONS = [
    "random forest", "gradient boosted trees", "decision tree", "support vector machine", "k-means",
    "Gaussian mixture model", "expectation maximization", "hidden Markov model", "Gaussian process",
    "logistic regression", "k-nearest neighbors", "Naive Bayes",
]
MECHANISM_OPTIONS = [
    "homeostasis", "immune memory", "niche competition", "phase transition", "symmetry breaking",
    "predictive coding", "observability", "mechanism design", "active inference", "self-organized criticality",
    "feedback control", "adaptive memory", "uncertainty reduction", "diversity pressure", "regime shift",
]
TASK_OPTIONS = [t.name for t in TASKS]

with st.sidebar:
    st.header("Discovery Settings")
    include_seed = st.checkbox("Include built-in mechanism seed library", value=True)
    n_candidates = st.slider("Candidates to sample", 50, 1000, 250, step=50)
    walk_steps = st.slider("Random-walk steps", 3, 20, 9)
    seed_mode = st.radio("Randomness", ["new seed", "fixed seed"], index=0)
    fixed_seed = st.number_input("Fixed seed", value=42, step=1)

    st.header("Filters")
    min_score = st.slider("Minimum total score", 0.0, 1.0, 0.0, step=0.05)
    top_k = st.slider("Show top K", 5, 100, 30)

st.markdown("### 1. Paper Input Layer")
st.write("Choose one input path. The friendliest path is **Auto-fetch papers**. It generates search queries inside this engine and calls no-LLM scholarly APIs.")

paper_mode = st.radio(
    "Paper source",
    ["Auto-fetch papers inside this engine", "Use my existing research tool API", "Paste existing paper blocks"],
    horizontal=True,
)

papers: list[PaperRecord] = []
fetch_log: list[str] = []

if paper_mode == "Auto-fetch papers inside this engine":
    st.markdown("#### Auto-fetch papers")
    a, b = st.columns([1, 1])
    with a:
        selected_ml = st.multiselect("Traditional ML focus", ML_FOCUS_OPTIONS, default=["random forest", "k-means", "Gaussian process"])
        selected_domains = st.multiselect("External disciplines", DOMAIN_OPTIONS, default=["biology", "neuroscience", "physics", "control theory", "economics"])
        selected_mechanisms = st.multiselect("Mechanism seeds", MECHANISM_OPTIONS, default=["homeostasis", "predictive coding", "phase transition", "mechanism design", "observability"])
    with b:
        selected_tasks = st.multiselect("Target task contexts", TASK_OPTIONS, default=TASK_OPTIONS[:4])
        sources = st.multiselect("No-LLM paper sources", ["OpenAlex", "Semantic Scholar", "arXiv"], default=["OpenAlex", "arXiv"])
        max_queries = st.slider("Generated search queries", 3, 30, 12)
        per_query = st.slider("Papers per query per source", 3, 30, 8)
        openalex_mailto = st.text_input("Optional email for OpenAlex polite pool", value="")

    queries = build_cross_domain_queries(
        ml_focus=selected_ml,
        domains=selected_domains,
        tasks=selected_tasks,
        mechanisms=selected_mechanisms,
        max_queries=int(max_queries),
    )
    with st.expander("Generated search queries", expanded=False):
        for q in queries:
            st.code(q, language="text")

    run_auto = st.button("Auto-fetch papers and run discovery", type="primary")
    if run_auto:
        if not sources:
            st.error("Select at least one paper source.")
        elif not queries:
            st.error("Select enough ML/domain/task/mechanism options to generate queries.")
        else:
            with st.spinner("Fetching papers from no-LLM scholarly APIs..."):
                try:
                    papers = fetch_from_sources(
                        queries=queries,
                        sources=sources,
                        per_query=int(per_query),
                        openalex_mailto=openalex_mailto.strip() or None,
                    )
                    fetch_log.append(f"Fetched and deduplicated {len(papers)} papers from {', '.join(sources)}.")
                except Exception as e:
                    st.error(f"Paper fetch failed: {e}")

elif paper_mode == "Use my existing research tool API":
    st.markdown("#### Existing research tool API")
    st.info("Use this only if your Autonomous Research app exposes a JSON API endpoint. A Streamlit UI URL alone usually is not an API.")
    api_url = st.text_input("API endpoint", value="")
    api_query = st.text_area(
        "API query",
        value="traditional machine learning cross-disciplinary mechanisms biology physics neuroscience economics control theory",
        height=90,
    )
    max_papers = st.slider("Max papers via API", 5, 100, 20)
    run_api = st.button("Call API and run discovery", type="primary")
    if run_api:
        if not api_url.strip():
            st.error("No API endpoint provided.")
        else:
            try:
                with st.spinner("Calling API..."):
                    papers = call_research_api(api_url.strip(), api_query, max_papers=max_papers)
            except Exception as e:
                st.error(f"API call failed: {e}")

else:
    st.markdown("#### Paste paper blocks")
    raw = st.text_area(
        "Paste JSON or plain-text paper blocks",
        height=260,
        placeholder='[{"title":"...", "abstract":"...", "domain_hint":"biology", "url":"..."}]',
    )
    run_paste = st.button("Run from pasted papers", type="primary")
    if run_paste:
        papers = parse_papers(raw)

if not papers:
    st.info("Run **Auto-fetch papers** to let this engine generate queries and collect papers directly. No LLM is used.")
    st.markdown("#### What happens after paper collection")
    st.markdown(
        """
        1. Extract mechanism atoms with TF-IDF + dictionaries + role keywords.  
        2. Build a heterogeneous graph: ML algorithms, weaknesses, mechanisms, tasks, domains, roles.  
        3. Run stochastic graph walks and weak semantic matching.  
        4. Score candidates by match, feasibility, novelty, diversity, and graph-path quality.  
        5. Export candidates and novelty-search queries for the next loop.
        """
    )
    st.stop()

seed = None if seed_mode == "new seed" else int(fixed_seed)
if seed is None:
    seed = int(time.time())

with st.spinner("Extracting mechanisms and building graph..."):
    mechanisms = extract_mechanisms(papers, include_seed=include_seed)
    g = build_graph(ML_ALGORITHMS, mechanisms, TASKS)
    candidates = propose_candidates(
        g=g,
        mls=ML_ALGORITHMS,
        mechanisms=mechanisms,
        tasks=TASKS,
        n=int(n_candidates),
        seed=int(seed),
        walk_steps=int(walk_steps),
    )
    candidates = [c for c in candidates if c.score_total >= min_score]
    candidates = candidates[:top_k]

st.success(f"Done. Seed={seed}. Papers={len(papers)}, mechanisms={len(mechanisms)}, graph nodes={g.number_of_nodes()}, edges={g.number_of_edges()}, candidates={len(candidates)}")
for msg in fetch_log:
    st.caption(msg)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Papers", len(papers))
m2.metric("Mechanisms", len(mechanisms))
m3.metric("Graph nodes", g.number_of_nodes())
m4.metric("Graph edges", g.number_of_edges())

with st.expander("Input papers", expanded=False):
    st.dataframe(pd.DataFrame([asdict(p) for p in papers]), use_container_width=True, height=300)

st.markdown("### 2. Extracted Mechanisms")
mech_df = pd.DataFrame([asdict(m) for m in mechanisms])
st.dataframe(mech_df, use_container_width=True, height=260)

st.markdown("### 3. Ranked Candidate Algorithm Intersections")
rank_rows = []
for c in candidates:
    rank_rows.append({
        "id": c.candidate_id,
        "score": round(c.score_total, 4),
        "base_algorithm": c.base_algorithm,
        "weakness": c.weakness,
        "mechanism": c.mechanism,
        "domain": c.mechanism_domain,
        "role": c.mechanism_role,
        "task": c.task,
        "match": round(c.score_match, 3),
        "novelty": round(c.score_novelty, 3),
        "feasibility": round(c.score_feasibility, 3),
        "diversity": round(c.score_diversity, 3),
        "graph": round(c.score_graph, 3),
    })
rank_df = pd.DataFrame(rank_rows)
st.dataframe(rank_df, use_container_width=True, height=380)

st.markdown("### 4. Candidate Detail")
if candidates:
    labels = [f"{i+1}. {c.base_algorithm} × {c.mechanism} → {c.task} | {c.score_total:.3f}" for i, c in enumerate(candidates)]
    selected = st.selectbox("Select candidate", labels)
    cand = candidates[labels.index(selected)]

    a, b = st.columns([1, 1])
    with a:
        st.markdown("#### Structural Intersection")
        st.write("**Base algorithm:**", cand.base_algorithm)
        st.write("**Weakness:**", cand.weakness)
        st.write("**Mechanism:**", cand.mechanism)
        st.write("**Domain:**", cand.mechanism_domain)
        st.write("**Role:**", cand.mechanism_role)
        st.write("**Task:**", cand.task)
        st.write("**Transfer operator:**", cand.transfer_operator)
    with b:
        st.markdown("#### Scores")
        st.json({
            "total": cand.score_total,
            "match": cand.score_match,
            "novelty": cand.score_novelty,
            "feasibility": cand.score_feasibility,
            "diversity": cand.score_diversity,
            "graph": cand.score_graph,
        })

    st.markdown("#### Weak-template Structured Spec")
    st.json(cand.structured_spec)

    st.markdown("#### Novelty Search Queries")
    st.caption("Feed these back into the auto-fetch layer or your research tool to check whether this intersection already exists.")
    for q in cand.novelty_queries:
        st.code(q, language="text")

    st.markdown("#### Random Walk Path")
    st.code("\n".join(cand.graph_path), language="text")

with st.expander("5. Heterogeneous graph edges", expanded=False):
    edges = []
    for u, v, d in list(g.edges(data=True))[:5000]:
        edges.append({"source": u, "target": v, "relation": d.get("relation"), "weight": d.get("weight")})
    st.dataframe(pd.DataFrame(edges), use_container_width=True, height=320)

st.markdown("### 6. Export")
export_candidates = json.dumps([c.to_dict() for c in candidates], ensure_ascii=False, indent=2)
export_memory = json.dumps({
    "seed": seed,
    "papers": [asdict(p) for p in papers],
    "mechanisms": [asdict(m) for m in mechanisms],
    "candidates": [c.to_dict() for c in candidates],
    "next_loop": [
        "Use novelty queries in the auto-fetch paper input layer.",
        "Add related papers back into the paper set.",
        "Re-run with fixed seed for reproducibility or new seed for exploration.",
        "Take top candidates into experiment implementation only after novelty check."
    ]
}, ensure_ascii=False, indent=2)

x1, x2, x3 = st.columns(3)
with x1:
    st.download_button("Download candidates.json", export_candidates, "candidates.json", "application/json")
with x2:
    st.download_button("Download research_memory.json", export_memory, "research_memory.json", "application/json")
with x3:
    st.download_button("Download ranking.csv", rank_df.to_csv(index=False).encode("utf-8"), "ranking.csv", "text/csv")

st.caption("This is intentionally no-LLM. The creativity comes from query generation, paper retrieval, graph structure, weak semantic matching, stochastic traversal, novelty/diversity pressure, and repeated paper-feedback loops.")
