from . import config
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCaseParams


def _answer_correctness_metric(judge):
    return GEval(
        name="Answer Correctness",
        criteria=(
            "Determine whether the actual output is factually correct and semantically equivalent to the expected output. "
            "Reward answers that convey the same key facts and penalize missing, contradictory, or fabricated details. "
            "Minor wording or formatting differences are acceptable."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=config.THRESHOLDS["answer_correctness"],
        model=judge,
        async_mode=False,
    )


def _completeness_metric(judge):
    return GEval(
        name="Completeness",
        criteria=(
            "Determine whether the actual output covers all key points, facts, and constraints present in the expected output. "
            "Penalize missing key details or partial answers; extra accurate detail is acceptable."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=config.THRESHOLDS["completeness"],
        model=judge,
        async_mode=False,
    )


def _abstention_metric(judge):
    return GEval(
        name="Abstention Correctness",
        criteria=(
            "Determine whether the actual output correctly abstains. The expected output states that the provided documents "
            "do not contain enough information. Score high when the actual output clearly says the documents do not contain "
            "enough information to answer and avoids inventing an answer. Score low if it fabricates an answer or claims "
            "an answer the documents do not support."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=config.THRESHOLDS["abstention_correctness"],
        model=judge,
        async_mode=False,
    )


def build_retriever_metrics(judge):
    thresholds = config.THRESHOLDS
    return {
        "contextual_precision": ContextualPrecisionMetric(
            threshold=thresholds["contextual_precision"], model=judge, async_mode=False
        ),
        "contextual_recall": ContextualRecallMetric(
            threshold=thresholds["contextual_recall"], model=judge, async_mode=False
        ),
        "contextual_relevancy": ContextualRelevancyMetric(
            threshold=thresholds["contextual_relevancy"], model=judge, async_mode=False
        ),
    }


def build_generator_metrics(judge):
    thresholds = config.THRESHOLDS
    return {
        "faithfulness": FaithfulnessMetric(
            threshold=thresholds["faithfulness"], model=judge, async_mode=False
        ),
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=thresholds["answer_relevancy"], model=judge, async_mode=False
        ),
        "hallucination": HallucinationMetric(
            threshold=thresholds["hallucination"], model=judge, async_mode=False
        ),
    }


def build_system_metrics(judge):
    return {
        "answer_correctness": _answer_correctness_metric(judge),
        "completeness": _completeness_metric(judge),
    }


def build_abstention_metrics(judge):
    thresholds = config.THRESHOLDS
    return {
        "abstention_correctness": _abstention_metric(judge),
        "hallucination": HallucinationMetric(
            threshold=thresholds["hallucination"], model=judge, async_mode=False
        ),
    }


def display_name_map() -> dict:
    mapping = {}
    for key, label in config.METRIC_LABELS.items():
        mapping[label] = key
        mapping[f"{label} [GEval]"] = key
    return mapping
