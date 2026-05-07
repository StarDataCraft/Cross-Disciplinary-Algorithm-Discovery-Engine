from __future__ import annotations

import json
import time
from dataclasses import asdict

import networkx as nx
import pandas as pd
import streamlit as st

from extractors import extract_mechanisms
from fusion import build_graph, propose_candidates
from io_utils import call_research_api, parse_papers
from library import ML_ALGORITHMS, SEED_MECHANISMS, TASKS
from models import Candidate, Mechanism, PaperRecord

st.set_page_config(
    page_title="Cross-Disciplinary Algorithm Discovery Engine",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Cross-Disciplinary Algorithm Discovery Engine")
st.caption("No-LLM, graph-based, stochastic discovery system for traditional ML × cross-disciplinary mechanisms")

with st.sidebar:
    st.header("Input")
    st.markdown("Your existing paper tool can be used first, then paste its output here.")
    st.code("https://autonomous-research-6d9ziskdbxl5nc5mphsnbg.streamlit.app/", language="text")

    api_url = st.text_input("Optional API endpoint", value="")
    api_query = st.text_area(
        "API query",
        value="traditional machine learning cross-disciplinary mechanisms biology physics neuroscience economics control theory",
        height=90,
    )
    max_papers = st.slider("Max papers via API", 5, 100, 20)

    st.header("Discovery")
    include_seed = st.checkbox("Include built-in mechanism seed library", value=True)
    n_candidates = st.slider("Candidates to sample", 50, 1000, 250, step=50)
    walk_steps = st.slider("Random-walk steps", 3, 20, 9)
    seed_mode = st.radio("Randomness", ["new seed", "fixed seed"], index=0)
    fixed_seed = st.number_input("Fixed seed", value=42, step=1)

    st.header("Filters")
    min_score = st.slider("Minimum total score", 0.0, 1.0, 0.0, step=0.05)
    top_k = st.slider("Show top K", 5, 100, 30)

st.markdown("### 1. Paper Input Layer")
raw = st.text_area(
    "Paste JSON or plain-text paper blocks from your Autonomous Research tool",
    height=260,
    placeholder='[{"title":"...", "abstract":"...", "domain_hint":"biology", "url":"..."}]',
)

c1, c2, c3 = st.columns([1, 1, 2])
with c1:
    run_paste = st.button("Run from pasted papers", type="primary")
with c2:
    run_api = st.button("Call optional API")
with c3:
    st.write("No LLM is used. Fusion is graph + TF-IDF + random walk + scoring.")

papers: list[PaperRecord] = []

if run_api:
    if not api_url.strip():
        st.error("No API endpoint provided. Paste papers manually, or expose an API endpoint for your research tool.")
    else:
        try:
            with st.spinner("Calling API..."):
                papers = call_research_api(api_url.strip(), api_query, max_papers=max_papers)
        except Exception as e:
            st.error(f"API call failed: {e}")

if run_paste:
    papers = parse_papers(raw)

if not papers:
    st.info("Paste paper outputs and click **Run from pasted papers**. The app also works with only the built-in mechanism library once you paste at least one small note/paper block.")
    with st.expander("Minimal demo input"):
        st.code(
            json.dumps([
                {
                    "title": "Predictive coding and adaptive perception",
                    "abstract": "Predictive coding uses feedback and prediction error to update internal representations under uncertainty.",
                    "domain_hint": "neuroscience"
                },
                {
                    "title": "Homeostatic regulation in biological systems",
                    "abstract": "Homeostasis regulates internal variables through feedback, adaptation and stability constraints under perturbation.",
                    "domain_hint": "biology"
                }
            ], indent=2),
            language="json",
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

m1, m2, m3, m4 = st.columns(4)
m1.metric("Papers", len(papers))
m2.metric("Mechanisms", len(mechanisms))
m3.metric("Graph nodes", g.number_of_nodes())
m4.metric("Graph edges", g.number_of_edges())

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
    st.caption("Feed these back into your Autonomous Research tool to check whether this intersection already exists.")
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
        "Use novelty queries in the research tool.",
        "Paste related papers back into this app.",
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

st.caption("This is intentionally no-LLM. The creativity comes from graph structure, weak semantic matching, stochastic traversal, novelty/diversity pressure, and repeated paper-feedback loops.")
