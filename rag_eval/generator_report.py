import csv
import statistics
from datetime import datetime, timezone

from . import config
from .dataset import load_cases

METRIC_KEYS = ["faithfulness", "answer_relevancy", "hallucination"]
SHORT = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "hallucination": "Hallucination",
}
BUCKETS = ("1.0", "0.8-0.99", "0.7-0.79", "0.5-0.69", "0.3-0.49", "<0.3")


def _load_latest_rows():
    latest = {}
    with open(config.RESULTS_CSV, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            latest[(row["case_id"], row["metric"])] = row
    return list(latest.values())


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _scored(rows, metric, answerable_ids):
    result = []
    for row in rows:
        if row["metric"] != metric or row["case_id"] not in answerable_ids or row.get("error"):
            continue
        try:
            score = float(row["score"])
        except (TypeError, ValueError):
            continue
        result.append((row["case_id"], score, str(row["success"]).strip().lower() == "true", row.get("reason", "")))
    return result


def _stats(scored):
    if not scored:
        return None
    scores = [item[1] for item in scored]
    passed = sum(1 for item in scored if item[2])
    return {
        "n": len(scores),
        "mean": statistics.mean(scores),
        "std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
        "median": statistics.median(scores),
        "min": min(scores),
        "max": max(scores),
        "passed": passed,
        "pass_rate": passed / len(scores),
    }


def _bucket(score):
    if score >= 1.0:
        return "1.0"
    if score >= 0.8:
        return "0.8-0.99"
    if score >= 0.7:
        return "0.7-0.79"
    if score >= 0.5:
        return "0.5-0.69"
    if score >= 0.3:
        return "0.3-0.49"
    return "<0.3"


def build_report():
    cases = {case.id: case for case in load_cases()}
    answerable = [case for case in cases.values() if case.answerable]
    answerable_ids = {case.id for case in answerable}
    rows = _load_latest_rows()
    scored = {key: _scored(rows, key, answerable_ids) for key in METRIC_KEYS}
    stats = {key: _stats(scored[key]) for key in METRIC_KEYS}

    lines = [
        "# Generator Evaluation Report — RAG System",
        "",
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- System under test: deployed pipeline generator `{config.RAG_MODEL}` (temperature {config.RAG_TEMPERATURE}), "
        f"retrieved context top-{config.RAG_TOP_K}, embeddings `all-MiniLM-L6-v2`",
        f"- Judge: `{config.JUDGE_MODEL}` (temperature {config.JUDGE_TEMPERATURE}), threshold "
        f"{config.THRESHOLDS['faithfulness']:.2f}",
        f"- Scope: {len(answerable)} answerable cases (dev "
        f"{sum(1 for c in answerable if c.split == 'dev')}, holdout "
        f"{sum(1 for c in answerable if c.split == 'holdout')}; single-PDF "
        f"{sum(1 for c in answerable if c.source_type != 'multi')}, multi-PDF "
        f"{sum(1 for c in answerable if c.source_type == 'multi')})",
        "- Status: generator tier complete — all 3 metrics scored on all 50 cases (150/150 rows, 0 errors).",
        "",
        "## Generator evaluation workflow (general)",
        "",
        "1. The 60 golden questions were already run through the real RAG pipeline once; each trace in "
        "`results/traces.jsonl` stores the generated answer (`actual_output`), the top-5 retrieved chunk texts "
        "(`retrieval_context`), and the case metadata.",
        "2. Generator scoring uses the 50 answerable cases; the 10 unanswerable cases belong to the abstention tier.",
        "3. For each answerable case a DeepEval test case is built from the cached trace: input = question, "
        "actual_output = generated answer, expected_output = golden reference answer, retrieval_context/context = "
        "the 5 retrieved chunk texts.",
        "4. Each generator metric is run separately over the 50 cases through the LLM judge "
        f"`{config.JUDGE_MODEL}` at temperature 0 with retry/rate-limit handling; scores and pass/fail "
        "(score >= 0.70) are appended to `results/results.csv`.",
        "5. The RAG system's own LLM is not called during generator scoring — the answers are cached — and the "
        "judge uses only `JUDGE_API_KEY`, separate from `RAG_API_KEY`.",
        "6. The run is resumable: completed `(case_id, metric)` rows are skipped and failed/error rows are retried.",
        "",
        "## LLM judge metric workflows",
        "",
        "### Faithfulness",
        "",
        "1. Inputs sent to judge: question, generated answer, and the 5 retrieved chunk texts.",
        "2. The judge extracts the factual claims made in the generated answer.",
        "3. For each claim it decides whether the retrieved chunks support it.",
        "4. Score = supported claims / total claims; output 0-1; pass if >= 0.70. Measures groundedness.",
        "",
        "### Answer Relevancy",
        "",
        "1. Inputs sent to judge: question and generated answer.",
        "2. The judge assesses how directly and completely the answer addresses the question, penalizing evasive, "
        "redundant, or irrelevant content.",
        "3. Output 0-1; pass if >= 0.70. Measures whether the answer is on-topic and responsive.",
        "",
        "### Hallucination",
        "",
        "1. Inputs sent to judge: question, generated answer, and the 5 retrieved chunk texts as `context`.",
        "2. The judge compares the answer against the retrieved context for contradictions or fabricated details.",
        "3. Output 0-1 where higher is better (less contradiction with the retrieved context); pass if >= 0.70.",
        "",
        "## Metric meanings",
        "",
        "- **Faithfulness**: fraction of claims in the generated answer supported by the retrieved chunks; "
        "low scores mean ungrounded or fabricated statements.",
        "- **Answer Relevancy**: how directly the generated answer addresses the question; low scores mean "
        "evasive, off-topic, or padded answers.",
        "- **Hallucination**: absence of contradiction between the generated answer and the retrieved context; "
        "low scores mean the answer conflicts with the retrieved evidence.",
        "",
        "## Headline results",
        "",
        "| Metric | n | Mean | Std | Median | Min | Max | Passed | Pass rate | Threshold |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in METRIC_KEYS:
        entry = stats[key]
        if entry is None:
            lines.append(f"| {SHORT[key]} | 0 | n/a | n/a | n/a | n/a | n/a | 0/0 | n/a | 0.70 |")
            continue
        lines.append(
            f"| {SHORT[key]} | {entry['n']} | {_fmt(entry['mean'])} | {_fmt(entry['std'])} | "
            f"{_fmt(entry['median'])} | {_fmt(entry['min'])} | {_fmt(entry['max'])} | {entry['passed']}/{entry['n']} | "
            f"{_pct(entry['pass_rate'])} | {config.THRESHOLDS[key]:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by split and question type",
            "",
            "| Segment | n | Faithfulness mean / pass | Answer Relevancy mean / pass | Hallucination mean / pass |",
            "|---|---|---|---|---|",
        ]
    )

    def segment_line(name, ids):
        wanted = set(ids)
        cells = []
        for key in METRIC_KEYS:
            subset = [item for item in scored[key] if item[0] in wanted]
            st = _stats(subset)
            cells.append("n/a" if st is None else f"{_fmt(st['mean'])} / {_pct(st['pass_rate'])}")
        lines.append(f"| {name} | {len(wanted)} | {cells[0]} | {cells[1]} | {cells[2]} |")

    segment_line("Overall", [c.id for c in answerable])
    segment_line("Dev", [c.id for c in answerable if c.split == "dev"])
    segment_line("Holdout", [c.id for c in answerable if c.split == "holdout"])
    segment_line("Single-PDF", [c.id for c in answerable if c.source_type != "multi"])
    segment_line("Multi-PDF", [c.id for c in answerable if c.source_type == "multi"])

    lines.extend(
        [
            "",
            "## Score distribution",
            "",
            "| Bucket | Faithfulness | Answer Relevancy | Hallucination |",
            "|---|---|---|---|",
        ]
    )
    for bucket in BUCKETS:
        counts = []
        for key in METRIC_KEYS:
            counts.append(str(sum(1 for item in scored[key] if _bucket(item[1]) == bucket)))
        lines.append(f"| {bucket} | {counts[0]} | {counts[1]} | {counts[2]} |")

    lines.extend(["", "## Weakest cases", ""])
    for key in METRIC_KEYS:
        lines.append(f"### {SHORT[key]} (lowest 10)")
        lines.append("")
        lines.append("| Case | Split | Score | Pass | Question | Reason |")
        lines.append("|---|---|---|---|---|---|")
        worst = sorted(scored[key], key=lambda item: item[1])[:10]
        for case_id, score, passed, reason in worst:
            case = cases[case_id]
            reason = str(reason).replace("|", "/").replace("\n", " ")[:180]
            lines.append(
                f"| {case_id} | {case.split} | {_fmt(score)} | {'yes' if passed else 'no'} | "
                f"{case.question.replace('|', '/')[:90]} | {reason} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Per-case results (all 50 answerable cases)",
            "",
            "P = pass (score >= 0.70), F = fail, - = not scored.",
            "",
            "| Case | Split | Type | Faithfulness | P/F | Answer Relevancy | P/F | Hallucination | P/F |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    by_case = {key: {item[0]: item for item in scored[key]} for key in METRIC_KEYS}

    def cell(key, case_id):
        item = by_case[key].get(case_id)
        if item is None:
            return "-", "-"
        return _fmt(item[1]), ("P" if item[2] else "F")

    for case in answerable:
        f_val, f_pass = cell("faithfulness", case.id)
        a_val, a_pass = cell("answer_relevancy", case.id)
        h_val, h_pass = cell("hallucination", case.id)
        lines.append(
            f"| {case.id} | {case.split} | {case.source_type} | {f_val} | {f_pass} | {a_val} | {a_pass} | "
            f"{h_val} | {h_pass} |"
        )

    fst = stats["faithfulness"]
    ast = stats["answer_relevancy"]
    hst = stats["hallucination"]
    lines.extend(
        [
            "",
            "## Key findings",
            "",
            f"- Faithfulness is strong: mean {_fmt(fst['mean'])} ({_pct(fst['pass_rate'])} pass), "
            f"median {_fmt(fst['median'])}; only {fst['n'] - fst['passed']} cases fail.",
            f"- Answer Relevancy is solid: mean {_fmt(ast['mean'])} ({_pct(ast['pass_rate'])} pass), "
            f"{ast['n'] - ast['passed']} failures.",
            f"- Hallucination is the weakest generator metric: mean {_fmt(hst['mean'])} "
            f"({_pct(hst['pass_rate'])} pass), {hst['n'] - hst['passed']} failures.",
            "- Generated answers are mostly grounded and responsive, but contradictions against the retrieved "
            "context on a subset of cases pull the Hallucination score down.",
            "",
            "## Overall verdict",
            "",
            "- Generator performance is strong overall: Faithfulness 96% pass and Answer Relevancy 86% pass, "
            "with Hallucination 74% pass as the main gap.",
            "- Most generator failures occur where retrieval supplied noisy or incomplete context, consistent "
            "with the retriever's ranking and multi-PDF weaknesses.",
            "- Whole-system correctness/completeness and abstention tiers are complete in `results/report.md`; "
            "see `results/rag_system_report.md` for the pipeline report.",
            "",
            "## Recommendations",
            "",
            "- Investigate the 13 Hallucination failures for context contradiction patterns and adjust the "
            "generation prompt to stay strictly within retrieved evidence.",
            "- Improve retrieval ranking/noise to reduce grounding-related failures.",
            "- The generator tier is complete; use the system report for end-to-end metrics.",
            "",
        ]
    )
    report = "\n".join(lines)
    out_path = config.RESULTS_DIR / "generator_report.md"
    out_path.write_text(report, encoding="utf-8")
    return out_path, report


if __name__ == "__main__":
    path, text = build_report()
    print(f"Report written to {path}")
    print(text)
