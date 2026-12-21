# Fintech Policy Factual Memory Bank

A local, disk-persistent vector store that gives AI agents access to verified account policy facts (interest rates, fees, tier eligibility) for a fictitious digital bank, with a cosine-distance guardrail that refuses to answer when the knowledge base doesn't contain a confident, direct answer.

Built to reduce the risk of AI agents hallucinating rates, fees, or policy terms that affect a customer's money, and to serve facts with millisecond local lookups. All organization names and facts in `data_source/` are fictitious and for demonstration only — this is not a source of real financial or investment advice.

The source facts are deliberately near-duplicates of each other (a variable savings APY, a fixed CD APY, and a credit card APR; a domestic wire fee and an international wire fee) so that retrieval has to tell apart semantically similar but factually distinct chunks, instead of just finding "the one fact in the corpus about X."

## How it works

```
data_source/fintech_policy_guide.txt
        │
        │  ingest.py: read + chunk
        ▼
SentenceTransformer (all-MiniLM-L6-v2, local, free)
        │  embed
        ▼
ChromaDB PersistentClient (./chroma_db_storage)
        │  collection: fintech_policy_knowledge
        ▼
   Disk-persisted vector store
        ▲
        │  embed query + similarity search
query.py: deterministic_rag()
        │  top-k retrieved chunks + cosine distances
        ▼
Cosine-distance guardrail (nearest distance > 0.5 → refuse, skip the LLM entirely)
        │  passes threshold
        ▼
Rigid system prompt + context injection
        │  temperature=0.0
        ▼
ChatOpenAI -> Ollama (localhost:11434/v1, llama3.2)
        │
        ▼
Grounded answer OR "Error: Insufficient data in internal knowledge base."
```

- **Ingestion** (`ingest.py`) reads the source document, splits it into individual fact chunks, embeds each chunk locally (no API keys, no external calls), and persists the vectors to disk with ChromaDB using a cosine-distance index (`hnsw:space: cosine`).
- **Query** (`query.py`) embeds the user's question and retrieves the closest matching fact(s) along with their cosine distances. If the nearest distance exceeds `DISTANCE_THRESHOLD` (0.5), the query is refused immediately — the LLM is never called. Otherwise, the retrieved context is passed to a local LLM (Llama 3.2 via Ollama) which answers strictly from that context at `temperature=0.0`, with the same guardrail string as a second line of defense if the context turns out not to directly answer the question.

## Project structure

```
fintech-policy-rag/
├── data_source/
│   └── fintech_policy_guide.txt  # Source-of-truth account policy facts (fictitious)
├── chroma_db_storage/              # Auto-created on first ingest.py run (git-ignored)
├── ingest.py                       # Embeds and persists facts into ChromaDB
├── query.py                        # Deterministic RAG query + guardrail
├── eval.py                         # Retrieval recall@k + guardrail threshold sweep
└── requirements.txt
```

## Prerequisites

- Python 3.9+ (a working `venv`/`pip` toolchain — on macOS, Homebrew's Python 3.12/3.14 builds have been observed to break `ensurepip` due to a broken `libexpat` link; the system Python at `/usr/bin/python3` is a reliable fallback)
- [Ollama](https://ollama.com) installed and running locally, with the `llama3.2` model pulled

## Setup

```bash
cd fintech-policy-rag

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Make sure Ollama is serving llama3.2
ollama pull llama3.2
```

## Usage

```bash
# 1. Build/refresh the local vector store from data_source/fintech_policy_guide.txt
python ingest.py

# 2. Run the deterministic RAG guardrail tests (needs Ollama running)
python query.py

# 3. Run the retrieval + guardrail evaluation (no Ollama needed - retrieval only)
python eval.py
```

`query.py` exposes a reusable function for ad-hoc questions:

```bash
python -c "from query import deterministic_rag; print(deterministic_rag('What is the fee for an international wire transfer?'))"
```

## Evaluation

`eval.py` scores the system against a hand-labeled set of 20 questions (14 answerable, each mapped to the specific fact it should retrieve; 6 out-of-scope, which should be refused):

- **Retrieval recall@k** - of the answerable questions, how many had their correct fact chunk actually come back in the top-k results. This is checked independently of the LLM, so it isolates retrieval failures from generation failures.
- **Guardrail precision/recall/F1, swept across thresholds 0.2-0.7** - scores the refuse/answer decision at each `DISTANCE_THRESHOLD` value against the labels, so the chosen threshold is backed by a number instead of a guess. Recall here is the more safety-critical number: a missed refusal (answering when it should have refused) risks the LLM making something up, whereas a false refusal (refusing when it could have answered) just means an unnecessary "insufficient data" response.
- **95% Wilson confidence intervals on every rate** - with only 6 out-of-scope and 14 answerable examples, a bare "100%" is a point estimate, not a population statistic. Wilson intervals report the honest range instead of overstating precision a 20-question set can't support.

Because the near-duplicate facts (savings APY vs. CD APY vs. credit card APR) are semantically close to each other, they're the places retrieval is most likely to slip — `eval.py` prints a `[MISS]` line for each one so they're easy to spot and investigate.

### Results

```
Retrieval recall@2: 14/14 = 100.0% (95% CI [78%-100%], n=14)

 thresh  precision   recall       f1   tp/fp/tn/fn   recall 95% CI
   0.20      33.3%   100.0%    50.0%   6/12/2/0   [61%-100%], n=6
   0.30      42.9%   100.0%    60.0%   6/8/6/0   [61%-100%], n=6
   0.40      50.0%   100.0%    66.7%   6/6/8/0   [61%-100%], n=6
   0.50      60.0%   100.0%    75.0%   6/4/10/0   [61%-100%], n=6
   0.60      83.3%    83.3%    83.3%   5/1/13/1   [44%-97%], n=6
   0.70      50.0%    16.7%    25.0%   1/1/13/5   [3%-56%], n=6
```

Retrieval recall@2 is a perfect 14/14 on this eval set, but with only 14 answerable questions the honest claim is "95% CI [78%-100%]," not a flat "100%" — the true population recall could plausibly be as low as 78% given this sample size.

The threshold sweep's highest-F1 point is 0.6 (83% precision / 83% recall), but that comes at the cost of missing 1 of the 6 out-of-scope questions - at threshold 0.6, that question reaches the LLM un-refused. Since a missed refusal here means a potentially hallucinated interest rate or fee, and a false refusal just means an unneeded "insufficient data" response, **`DISTANCE_THRESHOLD` is set to 0.5** instead of the F1-optimal 0.6: it's the highest threshold tested that still achieves 6/6 refusal recall on this eval set, trading precision down to 60% to avoid that hallucination-risk failure mode. Note the recall CI at every threshold from 0.2-0.5 is identical ([61%-100%], n=6) — with only 6 out-of-scope examples, these thresholds are statistically indistinguishable from each other on recall alone; 0.5 is preferred over 0.2-0.4 because it has visibly better precision (60% vs. 33-50%) for the same recall performance.

## Known limitations

- **Root-caused during manual testing:** with `n_results=2`, a question like "What is the APY on the Growth Savings account?" retrieved the correct fact at cosine distance 0.24 (well under the 0.5 guardrail threshold) *and* got refused anyway. Diagnosis: the second-nearest chunk retrieved alongside it was the near-duplicate CD-APY fact, and `llama3.2` — given two similar-looking "APY" facts in the same context — played it safe and refused rather than picking the correct one. The guardrail's distance check was never the problem; the LLM was confusing itself on its own retrieved context. Fixed by defaulting `n_results` to 1: since every chunk in this corpus is already a single atomic fact, the LLM never needs more than the nearest match, and removing the competing near-duplicate from its context resolved the false refusals.
- The cosine-distance guardrail (`DISTANCE_THRESHOLD = 0.5` in `query.py`) catches queries that are topically unrelated to anything in the knowledge base, but a query that is topically close to a stored fact yet still unanswerable by it can slip past the distance check — the system prompt's instruction to the LLM is the second line of defense for that case, and `llama3.2` (a small model) can still be inconsistent on heavily paraphrased questions even with a single fact in context.
- The near-duplicate facts (savings APY vs. CD APY vs. credit card APR; domestic vs. international wire fee) are the corpus's main retrieval stress test — expect occasional retrieval mix-ups here (e.g. a savings-rate question pulling in the CD fact as the nearest result) rather than on clearly unrelated questions.
- `fintech_policy_guide.txt` is chunked by newline (one fact per line). If you add multi-line facts, revisit the chunking strategy in `ingest.py`.
- The distance threshold was chosen heuristically for this small, single-domain corpus; a larger or more varied corpus would need it re-tuned empirically.

## Updating the knowledge base

Edit `data_source/fintech_policy_guide.txt` and re-run `python ingest.py`. New IDs are appended based on line position; if you need a clean rebuild, delete `chroma_db_storage/` first.
