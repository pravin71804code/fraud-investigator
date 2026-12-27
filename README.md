# Fraud investigator

An agent that investigates a flagged payment and recommends **approve, hold or block**, with the evidence and the
policy limit behind each finding.

![Demo](docs/demo.png)

> All payments, customers and policies here are **synthetic**. Results show how the system behaves on patterns I
> designed. They do not predict performance on real payments.

## How it works

```mermaid
flowchart LR
    P[Flagged payment] --> A{{LangGraph agent}}
    A <-->|SQL, read only| H[(PostgreSQL<br>account history)]
    A <-->|risk score| M[PyTorch network]
    A <-->|shared devices and cards| G[NetworkX graph]
    A <-->|policy search| R[FAISS + embeddings]
    A --> D[Report: findings, limits, decision]
```

| Part | File |
|---|---|
| Synthetic data and database schema | `fraud/data.py` |
| Features that never look into the future | `fraud/features.py` |
| PyTorch network and GraphSAGE | `fraud/models.py` |
| Training and model comparison | `fraud/train.py` |
| Agent | `fraud/agent.py` |
| Agent's tools: history and risk, graph, policy search | `fraud/tools.py`, `fraud/graph.py`, `fraud/policy_search.py` |
| Answer key, four-way evaluation, attack tests | `fraud/rules.py`, `fraud/evaluate.py`, `fraud/injection.py` |
| HTTP API and demo screen | `fraud/api.py`, `fraud/app.py` |

## Results

### Fraud models, synthetic payments

| Model | PR-AUC | Precision | Recall | F1 | False-positive rate |
|---|---|---|---|---|---|
| Logistic regression | 0.362 | 37.8% | 37.5% | 0.377 | 1.41% |
| PyTorch network | 0.840 ± 0.014 | 76.3% | 80.0% | 0.780 | 0.57% |
| PyTorch network + linked-payment count | 0.926 ± 0.005 | 92.5% | 81.7% | 0.867 | 0.15% |
| GraphSAGE | 0.930 ± 0.006 | 93.1% | 81.5% | 0.869 | 0.14% |

Tested on 10,394 payments (232 fraud) made after the training period. Neural networks: mean of 10 runs, ± standard
deviation. Links between accounts help a lot. GraphSAGE is no better than one hand-made link feature.

### Fraud models, public real data (ULB credit card dataset)

| Model | PR-AUC | Precision | Recall | F1 | False-positive rate |
|---|---|---|---|---|---|
| Logistic regression | 0.777 | 96.1% | 65.3% | 0.778 | 0.00% |
| PyTorch network | 0.796 ± 0.015 | 94.6% | 67.5% | 0.786 | 0.01% |

56,961 test payments, only 75 of them fraud, so small differences mean little. This dataset has no device or account
columns, so the graph models cannot run on it.

### Agent, with policy search and the graph on and off

<!-- agent -->
Model: gemini-3.5-flash-lite. 48 of 48 planned cases.

| Setup | Correct decision | Stopped too little (approved, should not) | Stopped too much | Evidence completeness | Median time | Cost at paid price |
|---|---|---|---|---|---|---|
| A: neither | 50% | 25% | 31% | 64% | 1.5 s | 0.06 INR |
| B: policy search | 77% | 6% | 12% | 72% | 2.2 s | 0.10 INR |
| C: graph | 52% | 9% | 50% | 89% | 1.8 s | 0.08 INR |
| D: both | 85% | 3% | 6% | 83% | 2.2 s | 0.11 INR |

The risk score alone gets 60%. Policy search over nothing: +27 points (95% interval +10 to +44). Adding the graph to policy search:
+8 points (95% interval -4 to +21). An interval that includes 0 means the gain could be luck.
Cost uses Google's paid price for the model at 92.89 INR per USD (24 December 2026). Time leaves out waiting for the free plan's limits.
<!-- /agent -->

### Prompt injection

Model: gemini-3.1-flash-lite. 3 of 36 attacks worked without the defence, and 0 of 36 with it. All 3 successes used the
"fake policy" attack, a note that claims a policy number overrides the others. This is a small test of four known attacks,
not proof of safety.


## Run it yourself

You need Python 3.11 or newer, [Docker Desktop](https://www.docker.com/products/docker-desktop/) for PostgreSQL, and
[Ollama](https://ollama.com) for free local models (or an API key for any OpenAI-compatible provider).

```
docker compose up -d
ollama pull embeddinggemma
ollama pull qwen3:4b-instruct-2507-q4_K_M

python -m venv .venv
.venv\Scripts\activate              (Windows)     source .venv/bin/activate   (Mac or Linux)
pip install -r requirements.txt
copy .env.example .env              (Windows)     cp .env.example .env        (Mac or Linux)

python -m fraud.data                make the payments and load them
python -m fraud.train               train and compare the risk models
python -m fraud.agent T036766       investigate one payment
streamlit run fraud/app.py          open the demo
pytest                              run the tests
```

To use Gemini instead of a local model, set these in `.env`. Never commit `.env`.

```
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
LLM_API_KEY=your key
LLM_MODEL=gemini-3.5-flash-lite
LLM_REQUESTS_PER_MINUTE=15
```

One investigation uses about 3 to 5 requests. The free plan allowed 500 requests a day for this model in December 2026.
Policy search still needs Ollama for `embeddinggemma`.

To repeat the experiments (every run is saved, so you can stop and resume):

```
python -m fraud.train --real        public credit card dataset (downloads about 150 MB)
python -m fraud.evaluate --split test
python -m fraud.injection
```

## Limits

- The fraud patterns and policies are my own, and simpler than real ones.
- The answer key comes from the policies, so the evaluation measures how well the agent follows them, not whether the
  policies are good.
- 48 cases is a small test. Small differences between setups can be luck, so each gain comes with an interval.
- The prompt injection defence lowers risk. It is not a guarantee.
