# Cross-Disciplinary Algorithm Discovery Engine

No-LLM Streamlit system for discovering intersections between traditional ML algorithm weaknesses and mechanisms from other disciplines.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

1. Upload this folder to a GitHub repo.
2. Deploy `app.py` on Streamlit Community Cloud.
3. Paste output from your Autonomous Research tool into the app.

## Design

No LLM is used. Fusion is done through:

- TF-IDF keyword extraction
- mechanism lexicon matching
- weak-form semantic matching via character/word TF-IDF
- heterogeneous graph construction
- random walk with restart
- novelty/diversity scoring
- minimal structured output templates

