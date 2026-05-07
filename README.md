# Cross-Disciplinary Algorithm Discovery Engine

A no-LLM, graph-based, stochastic system for discovering intersections between traditional machine learning algorithms and mechanisms from other disciplines.

## What changed in this version

The app no longer requires users to paste paper blocks first. It has an internal **Paper Input Layer** that can generate paper-search queries and fetch papers from no-LLM scholarly sources:

- OpenAlex
- arXiv
- Semantic Scholar

You can still paste papers or connect an existing research-tool API, but the default path is now:

```text
Select ML algorithms + external disciplines + mechanisms + tasks
→ generate search queries
→ fetch papers
→ extract mechanisms
→ build graph
→ stochastic candidate discovery
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

Repository structure:

```text
app.py
models.py
library.py
extractors.py
fusion.py
io_utils.py
paper_fetchers.py
requirements.txt
README.md
```

Set `app.py` as the main file.

## No LLM design

The system uses:

- TF-IDF keyphrase extraction
- dictionary/role-based mechanism extraction
- heterogeneous graph construction
- weighted random walks
- novelty/diversity scoring
- weak structured templates only for export
- no generative model calls

## Sources

The built-in fetcher uses public scholarly APIs. API availability/rate limits may vary. OpenAlex is usually the most stable default.
