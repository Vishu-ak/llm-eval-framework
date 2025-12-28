"""
HumanEval code generation benchmark.

Paper: "Evaluating Large Language Models Trained on Code" (Chen et al., 2021)
       https://arxiv.org/abs/2107.03374

Dataset: https://huggingface.co/datasets/openai/openai_humaneval

HumanEval consists of 164 hand-written Python programming problems.
Each problem provides a function signature + docstring; the model completes
the function body.  Evaluation uses pass@k — the probability of producing
at least one correct solution among k attempts.
"""

from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import io
import logging
import re
import signal
import textwrap
from typing import Any

from src.benchmarks.base import BaseBenchmark, BenchmarkSample

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Complete the following Python function. "
    "Return ONLY the function body code — no markdown, no explanation, "
    "no extra functions unless they are helpers needed by the solution."
)

PROMPT_TEMPLATE = "{prompt}\n    # Your implementation:"


class HumanEvalBenchmark(BaseBenchmark):
    """
    HumanEval code generation benchmark with pass@k evaluation.

    The model is given a function signature and docstring; it must generate
    the implementation.  The generated code is executed against the provided
    unit tests in a restricted sandbox.

    Attributes:
        k_values: List of k values for computing pass@k metrics.
        timeout_per_problem: Maximum seconds allowed per test execution.
        n_samples: Number of code generations per problem (for pass@k > 1).

    Security note:
        Code is executed in-process with a timeout. For production safety,
        use isolated subprocess/container execution.  The ``restricted``
        flag can be toggled to enable/disable execution entirely.
    """

    name = "humaneval"

    def __init__(
        self,
        num_samples: int = -1,
        few_shot: int = 0,
        seed: int = 42,
        k_values: list[int] | None = None,
        timeout_per_problem: float = 10.0,
        n_samples_per_problem: int = 1,
        execute_code: bool = True,
        dataset_name: str = "openai/openai_humaneval",
    ) -> None:
        """
        Args:
            num_samples: Number of HumanEval problems (-1 = all 164).
            few_shot: In-context demonstrations (not standard for HumanEval).
            seed: Random seed for sampling.
            k_values: k values for pass@k calculation.
            timeout_per_problem: Test execution timeout (seconds).
            n_samples_per_problem: Code samples per problem (for pass@k).
            execute_code: If False, fall back to syntax-only checking.
            dataset_name: HuggingFace dataset identifier.
        """
        super().__init__(num_samples=num_samples, few_shot=few_shot, seed=seed)
        self.k_values = k_values or [1]
        self.timeout = timeout_per_problem
        self.n_samples = n_samples_per_problem
        self.execute_code = execute_code
        self.dataset_name = dataset_name

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------

    def load(self) -> list[BenchmarkSample]:
        """
        Load HumanEval from HuggingFace.

        Returns:
            List of :class:`BenchmarkSample` with function prompts and test code.
        """
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise ImportError("pip install datasets") from e

        logger.info("Loading HumanEval…")
        dataset = load_dataset(self.dataset_name, split="test", trust_remote_code=True)

        samples: list[BenchmarkSample] = []
        for row in dataset:
            sample = BenchmarkSample(
                id=row["task_id"],
                prompt="",
                reference=row["canonical_solution"],
                metadata={
                    "task_id": row["task_id"],
                    "function_prompt": row["prompt"],
                    "test": row["test"],
                    "entry_point": row["entry_point"],
                    "canonical_solution": row["canonical_solution"],
                },
            )
            sample.prompt = self.format_prompt(sample)
            samples.append(sample)

        logger.info("Loaded %d HumanEval problems.", len(samples))
        return samples

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------

    def format_prompt(self, sample: BenchmarkSample) -> str:
        """
        Construct the code generation prompt.

        Args:
            sample: HumanEval sample.

        Returns:
            Formatted prompt string with function header + docstring.
        """
        func_prompt = sample.metadata.get("function_prompt", "")
        return f"{SYSTEM_PROMPT}\n\n{PROMPT_TEMPLATE.format(prompt=func_prompt)}"

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(self, prediction: str, sample: BenchmarkSample) -> dict[str, float]:
        """
        Execute the predicted code against HumanEval unit tests.

        Combines the original function prompt + predicted body + test harness,
        then runs ``exec`` with a timeout.

        Args:
            prediction: Raw model output (the function body).
            sample: HumanEval sample with test code.

        Returns:
            Dict with ``"pass"`` (1.0/0.0) and ``"syntax_ok"`` (1.0/0.0).
        """
        cleaned = self._clean_prediction(prediction, sample)
        syntax_ok = self._check_syntax(cleaned)

        if not syntax_ok:
            return {"accuracy": 0.0, "pass": 0.0, "syntax_ok": 0.0}

        if not self.execute_code:
            return {"accuracy": float(syntax_ok), "pass": 0.0, "syntax_ok": float(syntax_ok)}

        passed = self._execute_tests(cleaned, sample)

        return {
            "accuracy": 1.0 if passed else 0.0,
            "pass": 1.0 if passed else 0.0,
            "syntax_ok": float(syntax_ok),
        }

    def _clean_prediction(self, text: str, sample: BenchmarkSample) -> str:
        """
        Extract clean Python code from the model output.

        Strips markdown fences, leading/trailing whitespace, and
        reassembles the full function from the signature + body.

        Args:
            text: Raw model prediction.
            sample: Source sample containing the function prompt.

        Returns:
            Executable Python string (function prompt + generated body).
        """
        # Strip markdown code fences
        text = re.sub(r"```python\s*", "", text)
        text = re.sub(r"```\s*", "", text)

        func_prompt = sample.metadata.get("function_prompt", "")

        # If the model returned the full function, use it directly
        if func_prompt.split("(")[0].strip().replace("def ", "") in text:
            return text.strip()

        # Otherwise, append body to the signature
        body_lines = textwrap.indent(textwrap.dedent(text.strip()), "    ")
        return func_prompt + body_lines

    @staticmethod
    def _check_syntax(code: str) -> bool:
        """
        Parse the code with ``ast.parse`` to check for syntax errors.

        Args:
            code: Python source code string.

        Returns:
            True if syntax is valid.
        """
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def _execute_tests(self, code: str, sample: BenchmarkSample) -> bool:
        """
        Execute the generated code + test harness in a subprocess-like thread.

        Uses a ``ThreadPoolExecutor`` for timeout enforcement.
        The ``exec`` context is isolated from global state using a fresh dict.

        Args:
            code: Full Python source (function + body).
            sample: HumanEval sample with test code.

        Returns:
            True if all assertions pass within the timeout.
        """
        test_code = sample.metadata.get("test", "")
        entry_point = sample.metadata.get("entry_point", "")
        full_code = f"{code}\n\n{test_code}\n\ncheck({entry_point})"

        def run() -> bool:
            namespace: dict[str, Any] = {}
            stdout_capture = io.StringIO()
            try:
                with contextlib.redirect_stdout(stdout_capture):
                    exec(full_code, namespace)  # noqa: S102
                return True
            except Exception as exc:
                logger.debug("HumanEval test failed for %s: %s", entry_point, exc)
                return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(run)
            try:
                return future.result(timeout=self.timeout)
            except concurrent.futures.TimeoutError:
                logger.warning("Execution timeout for %s", sample.id)
                return False
            except Exception:
                return False

    # ------------------------------------------------------------------
    # pass@k computation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_pass_at_k(n: int, c: int, k: int) -> float:
        """
        Compute pass@k using the unbiased estimator from the HumanEval paper.

        pass@k = 1 − C(n-c, k) / C(n, k)

        where n = total samples, c = number of correct samples, k = k.

        Args:
            n: Total number of generated samples per problem.
            c: Number of samples that passed the tests.
            k: k value for pass@k.

        Returns:
            Estimated pass@k probability in [0, 1].
        """
        if n - c < k:
            return 1.0
        # Use the product form to avoid overflow
        result = 1.0
        for i in range(k):
            result *= (n - c - i) / (n - i)
        return 1.0 - result
