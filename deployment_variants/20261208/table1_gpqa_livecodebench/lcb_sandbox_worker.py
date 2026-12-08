"""This module runs only inside the LiveCodeBench judging sandbox."""
import json
import os
from pathlib import Path
import socket
import sys

from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
from lcb_runner.evaluation.compute_code_generation_metrics import evaluate_generations_by_problem
from lcb_runner.lm_styles import LMStyle
from lcb_runner.utils.extraction_utils import extract_code


def evaluate(job):
    if job.get("probe"):
        assert not Path("/data01").exists() and not Path("/root").exists()
        assert not Path("/dev/nvidia0").exists() and socket.if_nameindex() == [(1, "lo")]
        status = Path("/proc/self/status").read_text()
        assert status.split("CapEff:", 1)[1].splitlines()[0].strip() == "0000000000000000"
    problem = CodeGenerationProblem(**job["problem"])
    sample = problem.get_evaluation_sample()
    tests = len(problem.public_test_cases) + len(problem.private_test_cases)
    assert problem.public_test_cases and problem.private_test_cases
    code = extract_code(job["final_answer"] or "", LMStyle.OpenAIChat)
    if not code.strip():
        return dict(correct=False, status="invalid_model_answer",
                    public_tests=len(problem.public_test_cases), hidden_tests=len(problem.private_test_cases))
    [results], [metadata] = evaluate_generations_by_problem(([code], sample, False, 6))
    if metadata.get("error_code") == -5:
        return dict(correct=None, status="judge_error", reason=metadata.get("error"),
                    public_tests=len(problem.public_test_cases), hidden_tests=len(problem.private_test_cases))
    # The official codegeneration pass criterion is positive on every test.
    passed = len(results) == tests and all(ok > 0 for ok in results)
    return dict(correct=passed, status="scored", public_tests=len(problem.public_test_cases),
                hidden_tests=len(problem.private_test_cases), official_test_results=results, official_metadata=metadata)


if __name__ == "__main__":
    data = json.load(sys.stdin)
    result = evaluate(data)
    print(json.dumps(result, allow_nan=False, default=str), flush=True)
