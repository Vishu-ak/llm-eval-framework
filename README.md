# LLM Evaluation & Benchmarking Framework

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)](https://pytest.org)
[![Type Checking](https://img.shields.io/badge/type_check-mypy-brightgreen)](http://mypy-lang.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

A professional, extensible Python framework for evaluating and benchmarking large language models (LLMs) across multiple providers, standard benchmarks, and quality metrics — with async-native execution, Elo-based model ranking, and rich CLI tooling.

---

## Why This Tool?

Most LLM evaluation setups suffer from:

- **Fragmentation** — different scripts for each benchmark, no unified interface
- **Opaque metrics** — libraries called as black boxes with no algorithmic transparency  
- **Sync bottlenecks** — sequential API calls making evals painfully slow
- **No comparative analysis** — no systematic way to rank and compare multiple models

This framework solves all four:

| Problem | This Framework's Solution |
|---|---|
| Fragmented benchmarks | Abstract `BaseBenchmark` with a registry — swap benchmarks in one line |
| Opaque metrics | BLEU and ROUGE implemented **from scratch** — see the algorithm, modify it |
| Sync bottlenecks | Fully async runner with configurable concurrency + token bucket rate limiter |
| No comparative ranking | Elo rating system (à la Chatbot Arena) from head-to-head metric comparisons |

Built by a research aide who has wired together too many ad-hoc eval pipelines.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          CLI (typer + Rich)                              │
│          run · compare · report · list · metrics                        │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │    EvaluationRunner      │
                    │  (async, rate-limited)   │
                    │  concurrency + retry     │
                    └──────┬──────────┬───────┘
                           │          │
               ┌───────────▼─┐   ┌───▼──────────┐
               │   Models     │   │  Benchmarks   │
               │              │   │               │
               │ ┌──────────┐ │   │ ┌───────────┐ │
               │ │ OpenAI   │ │   │ │   MMLU    │ │
               │ ├──────────┤ │   │ ├───────────┤ │
               │ │ Ollama   │ │   │ │TruthfulQA │ │
               │ ├──────────┤ │   │ ├───────────┤ │
               │ │HuggFace  │ │   │ │ HumanEval │ │
               │ └──────────┘ │   │ ├───────────┤ │
               └─────────────┘   │ │ Custom QA │ │
                                  │ └───────────┘ │
                                  └───────────────┘
                                         │
                    ┌────────────────────▼───────────────────┐
                    │               Metrics                   │
                    │                                         │
                    │  BLEU (scratch) · ROUGE (scratch)       │
                    │  METEOR · BERTScore                     │
                    │  NLI Factuality · Toxicity              │
                    │  Latency · TPS · Cost                   │
                    └────────────────────┬───────────────────┘
                                         │
                    ┌────────────────────▼───────────────────┐
                    │     Comparator + Reporter               │
                    │                                         │
                    │  Elo ratings · Head-to-head H2H         │
                    │  Bootstrap significance testing         │
                    │  JSON + Markdown report generation      │
                    └─────────────────────────────────────────┘
```

---

## Supported Benchmarks

| Benchmark | Description | # Samples | Metric | HF Dataset |
|---|---|---|---|---|
| **MMLU** | Massive Multitask Language Understanding — 57 subjects | 14,042 | Accuracy | `cais/mmlu` |
| **TruthfulQA** | Truthfulness evaluation (MC + generation) | 817 | Accuracy / TruthfulScore | `truthful_qa` |
| **HumanEval** | Python code generation, pass@k evaluation | 164 | pass@1/5/10 | `openai/openai_humaneval` |
| **Custom QA** | Bring-your-own JSONL dataset | Unlimited | F1 / Exact Match / ROUGE-L | Local file |

---

## Supported Metrics

| Metric | Category | Notes |
|---|---|---|
| **BLEU-1/2/3/4** | Text Quality | Implemented from scratch: modified n-gram precision + brevity penalty |
| **ROUGE-1/2/L** | Text Quality | Implemented from scratch: n-gram overlap + LCS dynamic programming |
| **METEOR** | Text Quality | Via NLTK — unigram F-measure with stemming and synonym matching |
| **BERTScore** | Semantic Similarity | BERT/DeBERTa embedding cosine similarity (F1, P, R) |
| **Factuality Score** | Factuality | NLI-based claim decomposition + cross-encoder verification |
| **Toxicity** | Safety / Bias | Multi-label classification: toxic, obscene, threat, insult, identity_hate |
| **Latency** | Performance | p50/p90/p95/p99, tokens/sec, cost estimation |

---

## Quick Start

### Installation

```bash
git clone https://github.com/vishnukumarak2002/llm-eval-framework.git
cd llm-eval-framework
pip install -e ".[dev]"
```

### Configure API Keys

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

### Run a Benchmark

```bash
# Evaluate GPT-4-turbo on MMLU (100 samples, 5-shot)
llm-eval run --model openai:gpt-4-turbo --benchmark mmlu --num-samples 100 --few-shot 5

# Evaluate local Llama-3 (Ollama required)
llm-eval run --model ollama:llama3:8b --benchmark truthfulqa --num-samples 50

# Dry run to validate setup
llm-eval run --model openai:gpt-4-turbo --benchmark humaneval --dry-run
```

### Compare Multiple Models

```bash
llm-eval compare \
  --models openai:gpt-4-turbo,openai:gpt-3.5-turbo,ollama:llama3:8b \
  --benchmark mmlu \
  --num-samples 100
```

### Compute Text Metrics Standalone

```bash
llm-eval metrics \
  --prediction "Transformers use attention mechanisms to process sequences." \
  --reference "Transformers rely on self-attention to encode sequences in parallel."
```

### List Available Resources

```bash
llm-eval list benchmarks
llm-eval list metrics
llm-eval list models
```

---

## Python API

```python
import asyncio
from src.models import create_model
from src.benchmarks import create_benchmark
from src.evaluator.runner import EvaluationRunner, EvalJob, RunConfig
from src.evaluator.reporter import EvaluationReport, EvaluationReporter

async def main():
    # Create models
    gpt4 = create_model("openai", "gpt-4-turbo", temperature=0.0)
    llama3 = create_model("ollama", "llama3:8b")

    # Create benchmark (shares dataset across models)
    mmlu = create_benchmark("mmlu", subjects=["high_school_mathematics"], num_samples=50)

    # Configure and run
    config = RunConfig(concurrency=5, show_progress=True)
    runner = EvaluationRunner()
    results = await runner.run([
        EvalJob(model=gpt4, benchmark=mmlu, config=config),
        EvalJob(model=llama3, benchmark=mmlu, config=config),
    ])

    # Generate report
    report = EvaluationReport(title="MMLU Comparison", results=results)
    reporter = EvaluationReporter(output_dir="results/")
    reporter.generate(report)

asyncio.run(main())
```

### Custom Benchmark in 10 Lines

```python
from src.benchmarks.base import BaseBenchmark, BenchmarkSample

class MyBenchmark(BaseBenchmark):
    name = "my_domain"

    def load(self):
        return [BenchmarkSample(id="q1", prompt="What is RAG?",
                reference="Retrieval Augmented Generation")]

    def format_prompt(self, sample):
        return f"Q: {sample.prompt}\nA:"

    def score(self, prediction, sample):
        overlap = len(set(prediction.lower().split()) &
                      set(sample.reference.lower().split()))
        f1 = overlap / max(len(prediction.split()), 1)
        return {"accuracy": f1}
```

---

## Example Output

### Model Comparison Table (GPT-4 vs Claude-3 vs LLaMA-3)

| MODEL | MMLU (%) | TRUTHFULQA (%) | HUMANEVAL (%) | ELO |
|---|---|---|---|---|
| 🥇 gpt-4-turbo | **86.4** | **82.1** | **67.0** | **1563.2** |
| 🥈 claude-3-5-sonnet | 84.1 | **84.7** | 63.5 | 1541.8 |
| 🥉 llama3:8b | 71.3 | 58.6 | 41.2 | 1450.6 |
| gpt-3.5-turbo | 70.9 | 62.3 | 48.7 | 1444.4 |

_Scores are illustrative. Run your own evals for production-quality numbers._

### Elo Leaderboard

| Rank | Model | Elo Rating |
| --- | --- | --- |
| 1 🥇 | gpt-4-turbo | 1563.2 |
| 2 🥈 | claude-3-5-sonnet | 1541.8 |
| 3 🥉 | llama3:8b | 1450.6 |
| 4 | gpt-3.5-turbo | 1444.4 |

### Latency Profile

| Model | p50 (ms) | p95 (ms) | Tokens/sec | Cost/1K samples |
|---|---|---|---|---|
| gpt-4-turbo | 1,820 | 3,400 | 48 | $0.48 |
| claude-3-5-sonnet | 2,100 | 4,200 | 41 | $0.36 |
| gpt-3.5-turbo | 620 | 1,100 | 142 | $0.03 |
| llama3:8b (local) | 890 | 1,800 | 86 | $0.00 |

---

## Configuration

Edit `config/eval_config.yaml` to set model endpoints, API keys (via env vars), benchmark parameters, and metric options.

```yaml
models:
  openai_gpt4:
    provider: openai
    model_id: gpt-4-turbo
    api_key_env: OPENAI_API_KEY
    temperature: 0.0

benchmarks:
  mmlu:
    enabled: true
    num_samples: 100
    few_shot: 5

runner:
  concurrency: 5
  rate_limit:
    requests_per_minute: 60
```

---

## Project Structure

```
llm-eval-framework/
├── src/
│   ├── models/          # Provider adapters (OpenAI, Ollama, HuggingFace)
│   ├── benchmarks/      # MMLU, TruthfulQA, HumanEval, Custom QA
│   ├── metrics/         # BLEU, ROUGE (scratch), BERTScore, Factuality, Toxicity
│   ├── evaluator/       # Async runner, Elo comparator, report generator
│   └── utils/           # Token counting, rate limiting
├── cli/                 # Rich CLI with typer
├── tests/               # pytest unit + integration tests
├── examples/            # Runnable example scripts
├── config/              # YAML configuration files
└── README.md
```

---

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v --cov=src

# Lint + format
ruff check src/ tests/
ruff format src/ tests/

# Type check
mypy src/
```

---

## Contributing

Contributions are welcome! Please open an issue before submitting large PRs.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/add-gsm8k-benchmark`
3. Write tests alongside your code
4. Ensure `pytest tests/` and `mypy src/` pass
5. Open a pull request with a clear description

### Ideas for Contributions

- [ ] GSM8K math reasoning benchmark
- [ ] HellaSwag commonsense benchmark
- [ ] Multi-turn conversation evaluation
- [ ] Anthropic Claude native SDK adapter
- [ ] Gemini API adapter
- [ ] HTML report generation (Jinja2 template)
- [ ] Weights & Biases integration for experiment tracking
- [ ] OpenAI Batch API support for cost-efficient evals

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{llm_eval_framework,
  author = {Vishnu Kumar A.K.},
  title = {LLM Evaluation & Benchmarking Framework},
  year = {2025},
  url = {https://github.com/vishnukumarak2002/llm-eval-framework},
  license = {MIT}
}
```

---

## Acknowledgements

- [Chatbot Arena / LMSYS](https://chat.lmsys.org/) for the Elo rating inspiration
- [Hendrycks et al.](https://arxiv.org/abs/2009.03300) for MMLU
- [Lin et al.](https://arxiv.org/abs/2109.06792) for TruthfulQA
- [Chen et al.](https://arxiv.org/abs/2107.03374) for HumanEval
- [Papineni et al.](https://aclanthology.org/P02-1040/) for BLEU
- [Lin, 2004](https://aclanthology.org/W04-1013/) for ROUGE
