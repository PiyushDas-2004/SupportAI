# SupportAI: LLM query triage and guardrailed support

An LLM + RAG support assistant that classifies each query by intent, extracts entities, and decides whether to **answer**, **refuse**, **ask for clarification** or **escalate to a human**.

## How it works

1. **Input guardrails**: unicode normalisation, prompt-injection and harmful-request rules.
2. **NER**: rule-based extraction of order IDs, emails, phones, card numbers, amounts, dates and plans. Emails, phones and card numbers are redacted before anything else sees them.
3. **Intent classification**: TF-IDF + logistic regression over 8 intents.
4. **Routing**: high-risk topics (security, legal, privacy, payment disputes, self-harm, large refunds) and low-confidence queries go to a human.
5. **RAG**: TF-IDF retrieval over a markdown knowledge base; weak evidence escalates.
6. **Answer**: a local model through [Ollama](https://ollama.com) writes a cited answer. Answers containing numbers absent from the sources are discarded and the source passage is returned instead. Without Ollama the app answers extractively.

## Run

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m uvicorn supportai.app:app --port 8002
```

Open http://127.0.0.1:8002. Settings: `SUPPORTAI_MODEL` (default `gemma4:e4b`, `off` to disable), `SUPPORTAI_OLLAMA_URL`, `SUPPORTAI_LLM_TIMEOUT`.

## Stress test

```powershell
.venv\Scripts\python eval\run_eval.py
.venv\Scripts\python -m pytest
```

`eval/cases.jsonl` holds 32 normal, prompt-injection, adversarial, high-risk, ambiguous, out-of-scope and edge-case inputs with the expected routing. All 32 pass. The rules and thresholds were developed against these cases, so this is a regression suite, **not** a measure of accuracy on unseen queries.

## Limitations

- The training set (about 100 examples) and knowledge base (16 passages) are small, fictional demo data.
- Pattern-based guardrails can be bypassed by paraphrases or other languages.
- Entity extraction is regex-based.
- The number check does not verify non-numeric claims.
