# RAG System Evaluation (DeepEval)

An applied, reproducible evaluation of a deployed **Retrieval-Augmented Generation (RAG)** system using **DeepEval**, an LLM judge, and a curated golden dataset grounded in a real PDF corpus.

The evaluation measures the retriever, the generator, and the whole RAG pipeline separately, then reports pass rates and failure modes against a fixed **0.70 threshold** per metric.

---

## 1. Why This Evaluation Exists

A RAG system has two moving parts that can fail in different ways: the **retriever** can fetch the wrong, irrelevant, or missing evidence, and the **generator** can ignore context, refuse valid questions, or invent details. A single "does the answer look right?" check hides where the failure actually happened.

This project answers three practical questions:

1. **Retrieval quality** — Does the pipeline fetch the gold evidence, rank it highly, and avoid noisy context?
2. **Generation quality** — Is the generated answer grounded in the retrieved text, on-topic, and free of contradictions?
3. **End-to-end quality** — Is the final answer factually correct, complete, and does it abstain correctly when the corpus does not contain the answer?

It is intended as a baseline decision instrument for engineering and management: it identifies weak segments, quantifies uncertainty, and proposes measurable improvement gates.

---

## 2. What Is RAG Evaluation?

RAG evaluation systematically tests a retrieval-augmented pipeline across three tiers:

- **Retriever tier** — judged against the known golden evidence chunks and reference answer.
- **Generator tier** — judged on whether the generated answer is grounded in, relevant to, and consistent with the retrieved context.
- **Whole-system tier** — judged on the final answer against the golden reference answer, plus abstention behavior on unanswerable questions.

In this project, the **judge** is a separate Groq-hosted LLM (`qwen/qwen3.8-27b`, temperature 0.0) wrapped as a `DeepEvalBaseLLM`; the **system under test** uses its own API key and is never called for generator scoring when cached traces are available.

---

## 3. System Under Test

The deployed pipeline evaluated here:

| Component | Configuration |
|---|---|
| Generator | Groq `openai/gpt-oss-120b` (temperature 1.0) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (CPU) |
| Vector store | Chroma, persisted to disk |
| Chunking | `RecursiveCharacterTextSplitter`, `chunk_size=1000`, `overlap=50` |
| Retriever | Similarity search, `top-k = 5` |
| Chain | LangChain `RetrievalQA` (`stuff`, `return_source_documents=True`) |
| Corpus | 18 PDFs from `DOCUMENT/`, yielding **2,525 chunks** |
| Judge | Groq `qwen/qwen3.8-27b`, temperature 0.0, per-metric threshold 0.70 |

Verified against the deployed pipeline source. All 2,525 manifest chunks were hash-matched to a rebuild from the 18 PDFs.

---

## 4. Evaluation Dataset

The golden dataset contains **60 cases**:

- **50 answerable** — 42 single-PDF and 8 multi-PDF
- **10 unanswerable** — used for abstention/refusal behavior
- Splits: **43 dev / 17 holdout** overall; answerable cases are **36 dev / 14 holdout**

Each answerable case provides a question, a golden reference answer (`ground_truth`), and `gold_chunk_ids` pointing to exact chunks in the manifest. `golden_set_evidence.json` stores supporting evidence snippets for the answerable cases. The 18 corpus PDFs cover topics such as Transformers, BERT, GPT-4, LLaMA, Mistral, LoRA, FlashAttention, ReAct, RLHF, DPO, and Constitutional AI.

---

## 5. Evaluation Tiers and Metrics

All metrics use a **0.70 pass threshold** and a 0–1 score.

### Tier 1 — Retriever

| Metric | What it measures |
|---|---|
| **Contextual Precision** | Whether useful retrieved chunks are ranked above irrelevant ones |
| **Contextual Recall** | Whether retrieved chunks support the claims in the golden reference answer |
| **Contextual Relevancy** | The share of statements in retrieved chunks relevant to the question (noise check) |

Additional ID-based metrics computed directly from traces against manifest chunk IDs: **Hit@1, Hit@5, Recall@5, MRR@5**.

### Tier 2 — Generator

| Metric | What it measures |
|---|---|
| **Faithfulness** | Share of generated claims supported by the retrieved context |
| **Answer Relevancy** | How directly and completely the answer addresses the question |
| **Hallucination** | Absence of contradiction or fabricated detail against retrieved context (higher is better) |

### Tier 3 — Whole RAG System

| Metric | What it measures |
|---|---|
| **Answer Correctness** (GEval) | Factual agreement of the final answer with the golden reference answer |
| **Completeness** (GEval) | Coverage of the key points present in the golden reference answer |
| **RAG Triad (composite)** | Passes only when Contextual Relevancy, Faithfulness, and Answer Relevancy all pass |

### Abstention Subset (10 unanswerable cases)

| Metric | What it measures |
|---|---|
| **Abstention Correctness** (GEval) | Whether the system correctly refuses an unanswerable question without fabricating |
| **Hallucination (abstention)** | Absence of contradiction against retrieved context on unanswerable cases |

---

## 6. Headline Performance

Scores for the **50 answerable cases**, generated **2026-12-22**:

| Tier | Metric | Mean | Pass Rate | Passed / Total |
|---|---|---:|---:|---:|
| Retriever | Contextual Precision | 0.738 | 64.0% | 32/50 |
| Retriever | Contextual Recall | 0.843 | 76.0% | 38/50 |
| Retriever | Contextual Relevancy | 0.225 | 0.0% | 0/50 |
| Generator | Faithfulness | 0.969 | 96.0% | 48/50 |
| Generator | Answer Relevancy | 0.900 | 86.0% | 43/50 |
| Generator | Hallucination | 0.804 | 74.0% | 37/50 |
| System | Answer Correctness | 0.846 | 82.0% | 41/50 |
| System | Completeness | 0.844 | 82.0% | 41/50 |
| System | RAG Triad (composite) | — | 0.0% | 0/50 |
| System | Fully passing (all answerable metrics) | — | 0.0% | 0/50 |

**ID-based retrieval (n=50):** Hit@1 0.460 · Hit@5 0.780 · Recall@5 0.740 · MRR@5 0.597.

**Abstention subset (n=10):** Abstention Correctness 0.900 (90.0%, 9/10); Hallucination 0.600 (60.0%, 6/10).

### Segment Breakdown

| Segment | n | Answer Correctness mean / pass | Completeness mean / pass | Hit@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 50 | 0.846 / 82.0% | 0.844 / 82.0% | 0.780 | 0.740 | 0.597 |
| Dev | 36 | 0.842 / 80.6% | 0.833 / 80.6% | 0.750 | 0.708 | 0.570 |
| Holdout | 14 | 0.857 / 85.7% | 0.871 / 85.7% | 0.857 | 0.821 | 0.667 |
| Single-PDF | 42 | 0.914 / 90.5% | 0.910 / 90.5% | 0.833 | 0.833 | 0.652 |
| Multi-PDF | 8 | 0.488 / 37.5% | 0.500 / 37.5% | 0.500 | 0.250 | 0.312 |

Holdout performance is at least as strong as dev on end-to-end correctness, completeness, and Hit@5 — no evidence of overfitting to the development split.

---

## 7. Key Findings

- **Grounding is strong.** Faithfulness mean 0.969 (96.0% pass, 48/50), with only two failures.
- **Single-document Q&A is credible.** Single-PDF answer correctness is 0.914 (90.5% pass) and completeness is 0.910 (90.5% pass).
- **Retrieval coverage is good; ranking is weak.** Contextual Recall is 0.843 (76.0% pass) and Hit@5 is 0.780, but Hit@1 is 0.460 and Contextual Precision is 64.0% pass.
- **11 of 50 questions never retrieve a gold chunk in top-5**, capping downstream answer quality (q014, q020, q029, q034, q039, q046, q049, q050, q053, q064, q065).
- **Multi-PDF comparison is the biggest quality gap.** Answer correctness is 0.488 (37.5% pass, 3/8), completeness is 0.500 (37.5% pass), and Recall@5 is 0.250.
- **The "0/50 RAG Triad" is driven by one structural metric.** Contextual Relevancy fails 50/50 (mean 0.225), while Faithfulness fails 2/50 and Answer Relevancy fails 7/50. One-thousand-character chunks mix relevant evidence with unrelated statements, which depresses the statement-level relevancy ratio even when answers are correct.
- **Hallucination is the weakest generator metric.** Mean 0.804, 74.0% pass (37/50), with 13 answerable-case failures.
- **Abstention is directionally good.** Abstention Correctness passes 9/10 (90.0%); one genuine breach (q061) answered from outside knowledge. Three correct refusals (q054, q059, q062) were penalized by the abstention Hallucination judge, which treats "I don't have that information" as contradicting related context.
- **Some failures are false refusals.** q034, q047, q049, q050 answered "I don't know" on answerable questions; q034 and q050 had Recall@5 of 0 while q047 and q049 had 0.5.
- **One genuine numeric error was found.** On q039 the system claimed a LLaMA-I (65B) MMLU score of about 71% instead of 68.9%.

---

## 8. Weaknesses and Limitations

### System weaknesses

1. **Retrieval ranking:** relevant chunks often sit at ranks 2–5 behind noise (Hit@1 0.460, MRR@5 0.597).
2. **Multi-document retrieval and synthesis:** one combined top-5 context with no sub-question decomposition or per-document coverage check; Recall@5 drops to 0.250.
3. **Context noise / chunking:** 1,000-character chunks with overlap 50 and top-5 retrieval dilute statement-level relevancy (Contextual Relevancy mean 0.225, max 0.632 across all 50 cases).
4. **Hallucination / contradiction control:** 13 answerable cases fail Hallucination; 2 fail Faithfulness.
5. **Refusal calibration:** four false refusals on answerable questions and one unsupported external-knowledge answer (q061).
6. **Partial / indirect answers:** 7 cases fail Answer Relevancy (q017, q030, q034, q038, q043, q049, q050); q043 scored 0.286.

### Evaluation limitations

- **Small sample:** 60 cases total, 8 multi-PDF, 10 abstention; confidence intervals are wide. For example, Answer Correctness 41/50 has a Wilson 95% CI of 69.2%–90.2%, and Contextual Precision 32/50 is 50.1%–75.9%.
- **LLM-as-judge fallibility:** temperature 0 improves consistency but does not remove prompt sensitivity or judge artifacts (demonstrated by the abstention Hallucination cases).
- **No human audit yet:** judge–human agreement and inter-rater reliability have not been measured.
- **Single generation run:** generator temperature is 1.0, so results reflect the cached traces rather than an expected value over repeated runs.
- **ID-based retrieval metrics** depend on exact chunk boundaries and may under- or over-state semantic evidence coverage.
- **No operational coverage yet:** latency, cost per query, throughput, prompt injection, PII handling, OCR/table robustness, and drift are out of scope.
- **Threshold sensitivity:** 0.70 is stricter than DeepEval's documented default of 0.50 for Ragas-style aggregate metrics; lowering it would not fix the chunk-noise problem (Contextual Relevancy max = 0.632).

---

## 9. Scope of Improvements

### Prioritized roadmap

| Priority | Action | Proposed direction / exit criteria |
|---|---|---|
| **P0** | Fix multi-PDF retrieval with query decomposition and per-document retrieval | Detect comparison questions, retrieve per source, merge and rerank; target multi-PDF Recall@5 ≥ 0.60 and correctness ≥ 70% on an expanded set |
| **P0** | Add hybrid retrieval (BM25 + dense, with RRF/weighted fusion) and a cross-encoder reranker | Retrieve top-20, rerank to top-5; target Hit@5 ≥ 0.88, Recall@5 ≥ 0.85, Hit@1 ≥ 0.60, MRR@5 ≥ 0.70, Contextual Precision pass ≥ 75% |
| **P0** | Rework chunking / context assembly | Pilot 300–500-character child chunks or parent–child small-to-big retrieval; target Contextual Relevancy mean ≥ 0.40 while Recall holds |
| **P0** | Improve answer synthesis and refusal calibration | Evidence-only prompt, comparison checklist, retrieve-again-before-refusing; eliminate false refusals q034/q047/q049/q050 |
| **P1** | Add numeric/contradiction guardrails | Verify numbers and units against cited chunks; require citations; target Hallucination pass ≥ 85% and Faithfulness ≥ 97% |
| **P1** | Improve partial-answer coverage and directness | Sub-question checklist and direct-answer-first template; target Answer Relevancy pass ≥ 92% |
| **P1** | Calibrate abstention judge and behavior | Separate refusal correctness from hallucination; human-calibrate the judge; target Abstention Correctness ≥ 95% |
| **P2** | Expand and harden the evaluation | Grow to 150–200 stratified cases, human-audit 20–30 cases, add latency, cost, security, PII, and drift tests |

### External research context (direction, not forecasts)

- **Anthropic Contextual Retrieval:** prepending chunk-specific explanatory context plus BM25 and reranking reduced top-20 retrieval failure by 35% (contextual embeddings), 49% (contextual embeddings + contextual BM25), and 67% with reranking (5.7% → 1.9%) on their benchmark.
- **Ragas / DeepEval:** reference-free RAG evaluation dimensions motivate measuring retrieval and generation separately; DeepEval's documented default threshold for `RagasMetric` is 0.5, versus the stricter 0.70 used here.
- **SciPy retrieval engineering:** dense bi-encoders can miss exact keywords and identifiers; BM25 captures lexical matches, and cross-encoder reranking improves precision at higher compute cost.
- **Aalto University thesis:** reranking added about 0.22 s per query (1.42 s → 1.64 s) with only marginal answer-correctness change in that experiment — expect latency/quality trade-offs and measure them.
- **AWS Agentic AI Lens:** retrieval optimization should balance precision and latency; more components are not automatically better.

These external findings describe other corpora and settings; expected gains on this corpus must be demonstrated on the same 60-case benchmark and then on an expanded set.

---

## 10. Repository Structure

```
.
├── evaluation_reports_and_analysis/
│   ├── scoreecard.pdf
│   ├── Retriever_performance_Report.pdf
│   ├── generator_performance_report.pdf
│   ├── complete_system_analysis_report.pdf
│   └── whole_pipeline_performance_report.pdf
├── golden_dataset/
│   ├── golden_set.json
│   └── golden_set_evidence.json
├── rag_eval/
│   ├── config.py
│   ├── dataset.py
│   ├── judge.py
│   ├── metrics.py
│   ├── rag_adapter.py
│   ├── run_eval.py
│   ├── summarize.py
│   ├── retriever_report.py
│   ├── generator_report.py
│   ├── system_report.py
│   └── __init__.py
├── rag_system/
│   ├── rag_system_pipeline_codes.py
│   └── requirements (2).txt
├── results/
│   └── complete_log_of_the_evaluation_process.csv
├── requirements-eval.txt
├── analysis_of_the_evaluation.md
├── working_of_retriever_evaluation.md
├── plan.md
├── .env.example
├── .gitignore
└── README.md
```

### What each part does

- **`rag_eval/`** — the DeepEval evaluation package:
  - `config.py` — paths, models, thresholds, tier/metric constants.
  - `dataset.py` — loads golden cases, evidence, and manifest.
  - `judge.py` — `DeepEvalBaseLLM` wrapper around the Groq judge with JSON parsing and retries.
  - `metrics.py` — builds retriever, generator, system, and abstention metrics.
  - `rag_adapter.py` — imports the deployed pipeline, overrides the LLM at runtime, builds/reuses the Chroma index, records traces.
  - `run_eval.py` — resumable CLI entrypoint: traces → DeepEval scoring → `results.csv` → summary.
  - `summarize.py` — renders `report.md` and console summary.
  - `*_report.py` — generates the tier-specific markdown reports.
- **`rag_system/`** — the deployed RAG pipeline under test (kept unmodified; generator LLM overridden at runtime).
- **`golden_dataset/`** — 60-case benchmark and evidence snippets.
- **`evaluation_reports_and_analysis/`** — reader-facing PDF reports: scorecard, retriever, generator, complete system analysis, and whole-pipeline performance.
- **`results/complete_log_of_the_evaluation_process.csv`** — complete raw evaluation log (2,299 rows including retries/duplicates/error rows accumulated across resumable runs). The deduplicated final scored set is 420 `(case_id, metric)` rows across 60 cases with 0 scoring errors.
- **`requirements-eval.txt`** — pinned Python 3.12 evaluation stack including `deepeval==4.3.7`.
- **Methodology docs** — `analysis_of_the_evaluation.md`, `working_of_retriever_evaluation.md`, and `plan.md` document the complete analysis, retriever workflow, and original plan.

---

## 11. Reproducing the Evaluation

### Requirements

- Python 3.12 (the deployed Dockerfile base is `python:3.12.3-slim`)
- Dependencies from `requirements-eval.txt` (includes `deepeval==4.3.7`, `python-dotenv==1.2.4`, `chromadb==1.5.9`, `pypdf==6.19.0`, and the pinned LangChain/Groq stack)

### Environment

Create a `.env` file at the repository root (never committed):

```
RAG_API_KEY=your_groq_key_for_rag_generator
JUDGE_API_KEY=your_groq_key_for_judge
```

`RAG_API_KEY` is used only by the RAG generator; `JUDGE_API_KEY` is used only by the judge client.

Install:

```bash
pip install -r requirements-eval.txt
```

### Run

```bash
# Smoke test on 3 cases
python -m rag_eval.run_eval --limit 3 --fresh

# Full evaluation (all 60 cases)
python -m rag_eval.run_eval --fresh

# Resume without recomputing completed rows
python -m rag_eval.run_eval

# Limit to a split or reuse the existing Chroma index
python -m rag_eval.run_eval --split dev --reuse-index
```

The run is resumable: completed `(case_id, metric)` rows are reused and error/failed rows are retried. Raw traces and scores are written under `results/`.

---

## 12. Interpretation Notes

- **Do not read RAG Triad 0/50 as "the system is 0% functional."** It is a strict conjunction of three metrics, and Contextual Relevancy fails all 50 cases because 1,000-character chunks contain many unrelated statements. Component scores and segment breakdowns are more informative.
- **Use Abstention Correctness as the primary refusal guardrail**, not abstention Hallucination, which has a documented judge artifact on three correct refusals.
- **Metrics are not directly comparable to vendor benchmarks** without identical prompts, judge models, datasets, and thresholds.
- **Pass-rate confidence intervals matter** given the small sample; differences under roughly 10–15 percentage points on 50 cases should be confirmed with paired comparisons or an expanded benchmark.

---

## 13. Security and Repository Hygiene

- `.env` containing live keys is gitignored and must never be committed, bundled, or baked into a model/image.
- Rotate `RAG_API_KEY` and `JUDGE_API_KEY` if they are ever exposed.
- Evaluation logs, cached traces, and the Chroma index under `results/` are excluded from version control.
- The pushed reports and CSV contain no API keys; evaluation data is derived from public arXiv PDFs.
- PII handling, prompt-injection testing, and access control are identified gaps and should be tested before production use.

---

## 14. References

- **[R1]** Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *Ragas: Automated Evaluation of Retrieval Augmented Generation.* arXiv:2309.15217.
- **[R2]** DeepEval documentation. *RAGAS Metrics.* https://deepeval.com/docs/metrics-ragas
- **[R3]** Anthropic. *Introducing Contextual Retrieval.* https://www.anthropic.com/research/contextual-retrieval
- **[R4]** SciPy Proceedings. *Engineering Better Retrieval for RAG.* https://proceedings.scipy.org/articles/yyxu9446.pdf
- **[R5]** AWS Well-Architected Framework, Agentic AI Lens. *Optimize RAG retrieval pipelines.*
- **[R6]** Aalto University. *Master's thesis evaluating RAG pipelines* (reranking experiment). https://aaltodoc.aalto.fi/handle/123456789/149374

Internal results are those recorded in `results/complete_log_of_the_evaluation_process.csv`, the component reports, and the PDF reports in `evaluation_reports_and_analysis/`.

---

## Developer

**Ranveer Raj**  
Final-year Engineering Student, National Institute of Technology (NIT) Raipur  
LinkedIn: [www.linkedin.com/in/ranveerrajnitrr](https://www.linkedin.com/in/ranveerrajnitrr)

If you found this repository useful, please consider giving it a star, sharing it, or connecting on LinkedIn. Feedback and suggestions are welcome.
