import os
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DOCUMENT_DIR = ROOT / "DOCUMENT"
GOLDEN_SET_PATH = ROOT / "golden_set.json"
GOLDEN_EVIDENCE_PATH = ROOT / "golden_set_evidence.json"
CHUNK_MANIFEST_PATH = ROOT / "chunk_manifest.json"

RESULTS_DIR = ROOT / "results"
CHROMA_DIR = RESULTS_DIR / "chroma"
TRACES_PATH = RESULTS_DIR / "traces.jsonl"
RESULTS_CSV = RESULTS_DIR / "results.csv"
REPORT_PATH = RESULTS_DIR / "report.md"

RAG_MODEL = "openai/gpt-oss-120b"
RAG_API_KEY = os.getenv("RAG_API_KEY", "")
RAG_TEMPERATURE = 1.0
RAG_TOP_K = 5
RAG_MAX_RETRIES = 8
RAG_MAX_WAIT_SECONDS = 300.0

JUDGE_MODEL = "qwen/qwen3.8-27b"
JUDGE_API_KEY = os.getenv("JUDGE_API_KEY", "")
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_RETRIES = 10
JUDGE_MAX_WAIT_SECONDS = 120.0

THRESHOLDS = {
    "contextual_precision": 0.7,
    "contextual_recall": 0.7,
    "contextual_relevancy": 0.7,
    "faithfulness": 0.7,
    "answer_relevancy": 0.7,
    "hallucination": 0.7,
    "answer_correctness": 0.7,
    "completeness": 0.7,
    "abstention_correctness": 0.7,
}

RETRIEVER_METRICS = ["contextual_precision", "contextual_recall", "contextual_relevancy"]
GENERATOR_METRICS = ["faithfulness", "answer_relevancy", "hallucination"]
SYSTEM_METRICS = ["answer_correctness", "completeness"]
ABSTENTION_METRICS = ["abstention_correctness", "hallucination"]
RAG_TRIAD = ["contextual_relevancy", "faithfulness", "answer_relevancy"]

METRIC_LABELS = {
    "contextual_precision": "Contextual Precision",
    "contextual_recall": "Contextual Recall",
    "contextual_relevancy": "Contextual Relevancy",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "hallucination": "Hallucination",
    "answer_correctness": "Answer Correctness",
    "completeness": "Completeness",
    "abstention_correctness": "Abstention Correctness",
}

METRIC_TIERS = {
    "contextual_precision": "retriever",
    "contextual_recall": "retriever",
    "contextual_relevancy": "retriever",
    "faithfulness": "generator",
    "answer_relevancy": "generator",
    "hallucination": "generator",
    "answer_correctness": "system",
    "completeness": "system",
    "abstention_correctness": "abstention",
}

GEVAL_METRICS = {"answer_correctness", "completeness", "abstention_correctness"}
