# Atlas — Document Intelligence & RAG Assistant

A source-grounded PDF question-answering application with semantic retrieval, FAISS cosine similarity, page-level citations, an explicit insufficient-evidence response, and an optional OpenAI-compatible LLM. It also runs with an offline TF-IDF/extractive baseline; no API key is required.

## Quick start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Select semantic retrieval (downloads the public Apache-2.0 MiniLM model on first use) or offline TF-IDF, upload PDFs (or use the original example corpus), and build the index. PDFs with no selectable text are rejected; run OCR before upload. Documents and embeddings are held only in the active session.

### Optional LLM
Run a local OpenAI-compatible endpoint (e.g. Ollama with llama3.2). Set `RAG_LLM_URL`, `RAG_LLM_MODEL`, and, only if needed, `RAG_LLM_KEY` in your environment. Select LLM mode to explicitly send retrieved excerpts to that endpoint. The default is extractive evidence, and invalid LLM citations or endpoint failures fall back to evidence quotes. Do not process confidential documents through a remote endpoint without permission. Never commit API keys.

## Architecture
PDF text + page metadata → overlapping word chunks → MiniLM normalized vectors (or TF-IDF) → FAISS inner product → ranked evidence sentences → quoted answer or grounded LLM → citations and abstention.

## Evaluation
```bash
python evaluate.py --backend tfidf
python evaluate.py --backend semantic
python -m pytest -q
```
The benchmark has six hand-labeled questions on the original demo documents, including two unanswerable questions. It measures Recall@3, expected answer phrase match and unsupported-question abstention; these are small sanity checks, not generalization or complete faithfulness guarantees. LLM mode is optional and requires a separately configured model. The heuristic citation/lexical check cannot prove factual consistency.

## Portfolio discussion
Explain chunk size and overlap, cosine similarity, semantic vs lexical retrieval, prompt injection as untrusted document text, retrieval metrics, hallucination mitigation and the limits of a small benchmark.

### Recorded experiment
Both the offline TF-IDF and MiniLM semantic retrieval runs achieved 4/4 supported-answer phrase matches, 4/4 source hits at rank 3, and 2/2 correct abstentions on the six original demo questions. See `evaluation.json` and `evaluation_semantic.json` for each response. This is a tiny controlled test, not a broad accuracy claim.
