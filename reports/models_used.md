# Models Used

| File | Model | Use | Billing |
| --- | --- | --- | --- |
| `src/data/generate_goldens.py` | `gpt-5.4-mini` | Golden generation and context quality critic | AICredits API usage |
| `src/data/generate_goldens.py` | `gpt-5-mini` | Golden quality filtration | AICredits API usage |
| `src/data/generate_goldens.py` | `text-embedding-3-small` | Embeddings for golden context construction | AICredits API usage |
| `src/app/rag_workflow.py` | `gpt-5-mini` | Answers user questions from retrieved transcript context | Remote API usage |
| `src/app/rag_workflow.py` | `text-embedding-3-small` | Embeds transcript chunks and retrieval queries | Remote API usage |
| `src/evals/application_evals/evaluate_rag_app.py` | `gpt-5.4-mini` | Judges the application evaluation metrics | Remote API usage |

All OpenAI-compatible requests are routed through AICredits using `AICREDITS_API_KEY`. This records configured models, not a cost estimate; spend depends on tokens, retries, and evaluation cases. Check the AICredits usage page after a small run.
