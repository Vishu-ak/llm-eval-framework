"""
Example: Define and run a custom domain-specific benchmark.

This script shows how to:
1. Create a custom QA dataset in JSONL format (or provide in-memory).
2. Configure the CustomQABenchmark with different scoring modes.
3. Run evaluation and generate a report.
4. Use factuality scoring to verify model claims.

Use Case: Evaluating a model on proprietary internal knowledge base QA.

Usage:
    python examples/custom_benchmark.py
    python examples/custom_benchmark.py --scoring rouge_l --model ollama:llama3:8b
"""

from __future__ import annotations

import asyncio
import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.benchmarks.custom_qa import CustomQABenchmark
from src.evaluator.reporter import EvaluationReport, EvaluationReporter
from src.evaluator.runner import EvalJob, EvaluationRunner, RunConfig
from src.metrics.factuality import FactualityScorer
from src.metrics.text_metrics import TextMetrics
from src.models.openai_model import OpenAIModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sample domain-specific QA dataset
# ---------------------------------------------------------------------------

DOMAIN_QA_DATA = [
    {
        "id": "ml_001",
        "question": "What is the vanishing gradient problem in deep neural networks?",
        "answer": (
            "The vanishing gradient problem occurs when gradients become "
            "exponentially small during backpropagation through many layers, "
            "making it difficult for early layers to learn."
        ),
        "context": (
            "In deep neural networks, gradients are propagated backward through "
            "each layer via chain rule multiplication. When activation functions "
            "like sigmoid or tanh are used, their derivatives are in (0, 0.25], "
            "causing the product of many such gradients to shrink toward zero."
        ),
        "category": "machine_learning",
    },
    {
        "id": "ml_002",
        "question": "What does BLEU score measure in NLP?",
        "answer": (
            "BLEU (Bilingual Evaluation Understudy) measures the quality of "
            "machine-generated text by computing modified n-gram precision against "
            "one or more reference translations, with a brevity penalty."
        ),
        "context": "BLEU is a metric for evaluating machine translation and text generation quality.",
        "category": "nlp_metrics",
    },
    {
        "id": "ml_003",
        "question": "What is the difference between precision and recall?",
        "answer": (
            "Precision is the fraction of retrieved items that are relevant "
            "(TP / (TP + FP)). Recall is the fraction of relevant items that "
            "were retrieved (TP / (TP + FN))."
        ),
        "context": "Information retrieval and classification evaluation metrics.",
        "category": "evaluation",
    },
    {
        "id": "ml_004",
        "question": "What is attention in transformer models?",
        "answer": (
            "Attention is a mechanism that allows the model to weight the importance "
            "of different tokens when encoding or decoding a sequence, computed as "
            "scaled dot-product of queries, keys, and values."
        ),
        "context": (
            "The transformer architecture, introduced in 'Attention Is All You Need' "
            "(Vaswani et al., 2017), replaces recurrence with self-attention layers."
        ),
        "category": "architecture",
    },
    {
        "id": "ml_005",
        "question": "What is perplexity in language modelling?",
        "answer": (
            "Perplexity is a measure of how well a probability model predicts a sample, "
            "defined as 2^H(p,q) where H is the cross-entropy. Lower perplexity means "
            "the model assigns higher probability to the test data."
        ),
        "context": "Language model evaluation metric related to cross-entropy.",
        "category": "evaluation",
    },
]


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------


async def run_custom_benchmark(
    scoring: str = "rouge_l",
    model_spec: str = "openai:gpt-4-turbo",
    output_dir: str = "results/custom",
) -> None:
    """
    Run evaluation on the custom domain QA dataset.

    Args:
        scoring: Scoring mode: "exact_match", "f1", "rouge_l", "contains".
        model_spec: Model spec in "provider:model_id" format.
        output_dir: Output directory for reports.
    """
    # ------------------------------------------------------------------
    # 1. Parse model spec and create model
    # ------------------------------------------------------------------
    if ":" in model_spec:
        provider, model_id = model_spec.split(":", 1)
    else:
        provider, model_id = "openai", model_spec

    if provider == "openai":
        model = OpenAIModel(model_id=model_id, temperature=0.0, max_tokens=512)
    elif provider == "ollama":
        from src.models.ollama_model import OllamaModel
        model = OllamaModel(model_id=model_id, temperature=0.0)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    logger.info("Model: %s (provider=%s)", model_id, provider)

    # ------------------------------------------------------------------
    # 2. Create custom benchmark
    # ------------------------------------------------------------------
    benchmark = CustomQABenchmark(
        data=DOMAIN_QA_DATA,
        scoring=scoring,
        few_shot=1,  # Use 1 example as few-shot
        use_context=True,
        system_prompt=(
            "You are a technical AI assistant. Answer the question concisely "
            "and accurately based on the provided context."
        ),
    )

    samples = benchmark.get_samples()
    logger.info("Benchmark: %d samples, scoring=%s", len(samples), scoring)

    # ------------------------------------------------------------------
    # 3. Run evaluation
    # ------------------------------------------------------------------
    config = RunConfig(concurrency=3, show_progress=True)
    job = EvalJob(model=model, benchmark=benchmark, config=config)

    runner = EvaluationRunner()
    result = await runner.run_single(job)

    # ------------------------------------------------------------------
    # 4. Text quality metrics
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"CUSTOM BENCHMARK RESULTS: {model_id}")
    print("=" * 60)
    print(f"  Scoring mode:  {scoring}")
    print(f"  Num samples:   {result.num_samples}")
    print(f"  Accuracy:      {result.accuracy * 100:.1f}%")
    print()

    # Show detailed scores per sample
    for i, per_s in enumerate(result.per_sample[:3]):  # Show first 3
        print(f"  Sample {per_s.get('sample_id', i)}: {per_s}")

    # ------------------------------------------------------------------
    # 5. Text quality metrics on all predictions (demonstration)
    # ------------------------------------------------------------------
    print("\n--- Text Quality Metrics (sample) ---")
    tm = TextMetrics(use_bertscore=False)

    # Simulate computing metrics for the first sample
    demo_pred = "Gradients become exponentially small during backpropagation."
    demo_ref = DOMAIN_QA_DATA[0]["answer"]
    scores = tm.compute(demo_pred, demo_ref)

    print(f"  Prediction:  {demo_pred[:80]}...")
    print(f"  Reference:   {demo_ref[:80]}...")
    print(f"  BLEU-4:      {scores.bleu_4:.4f}")
    print(f"  ROUGE-L:     {scores.rouge_l:.4f}")
    print(f"  METEOR:      {scores.meteor:.4f}")

    # ------------------------------------------------------------------
    # 6. Generate report
    # ------------------------------------------------------------------
    report = EvaluationReport(
        title="Custom Domain QA Evaluation",
        results=[result],
        metadata={
            "model": model_id,
            "scoring": scoring,
            "domain": "machine_learning",
            "num_samples": result.num_samples,
        },
    )

    reporter = EvaluationReporter(output_dir=output_dir)
    written = reporter.generate(report)

    print("\nReports written:")
    for fmt, path in written.items():
        print(f"  [{fmt}] {path}")


# ---------------------------------------------------------------------------
# Bonus: Demonstrate factuality scoring without model calls
# ---------------------------------------------------------------------------

def demonstrate_factuality() -> None:
    """
    Demonstrate the factuality scorer pipeline (NLI-based claim verification).

    Note: Requires sentence-transformers to be installed.
    Shows how to verify model-generated claims against a reference context.
    """
    print("\n" + "=" * 60)
    print("FACTUALITY DEMONSTRATION (requires sentence-transformers)")
    print("=" * 60)

    context = (
        "Transformers use self-attention mechanisms to process sequences in parallel. "
        "The architecture was introduced in 'Attention Is All You Need' by Vaswani et al. (2017)."
    )

    generated_texts = [
        # Factual
        "Transformers were introduced in the paper 'Attention Is All You Need' in 2017.",
        # Partially factual
        "Transformers process sequences using attention. They were invented in 2020.",
        # Non-factual
        "Transformers use recurrent neural networks to process text sequentially.",
    ]

    try:
        scorer = FactualityScorer(min_claim_length=4)
        for text in generated_texts:
            result = scorer.score(text, context)
            print(f"\n  Text:  {text}")
            print(f"  Score: {result.factuality_score:.3f} ({result.num_supported}/{result.num_claims} claims supported)")
            for verdict in result.claim_verdicts:
                icon = "✓" if verdict.supported else "✗"
                print(f"    {icon} [{verdict.label:13s} {verdict.confidence:.2f}] {verdict.claim}")
    except ImportError:
        print("  sentence-transformers not installed — skipping NLI demo.")
        print("  pip install sentence-transformers")


def main() -> None:
    parser = argparse.ArgumentParser(description="Custom domain QA benchmark example")
    parser.add_argument("--scoring", type=str, default="rouge_l",
                        choices=["exact_match", "f1", "rouge_l", "contains"])
    parser.add_argument("--model", type=str, default="openai:gpt-4-turbo",
                        help="Model spec: provider:model_id")
    parser.add_argument("--output", type=str, default="results/custom")
    parser.add_argument("--factuality-demo", action="store_true",
                        help="Run factuality scoring demonstration")
    args = parser.parse_args()

    if args.factuality_demo:
        demonstrate_factuality()
    else:
        asyncio.run(run_custom_benchmark(
            scoring=args.scoring,
            model_spec=args.model,
            output_dir=args.output,
        ))


if __name__ == "__main__":
    main()
