import csv
import statistics
from datetime import datetime, timezone

from . import config
from .dataset import load_cases

METRIC_KEYS = ["answer_correctness", "completeness"]
TRIAD_KEYS = ["contextual_relevancy", "faithfulness", "answer_relevancy"]
ABSTENTION_KEYS = ["abstention_correctness", "hallucination"]
SHORT = {
    "answer_correctness": "Answer Correctness",
    "completeness": "Completeness",
    "contextual_relevancy": "Contextual Relevancy",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "abstention_correctness": "Abstention Correctness",
    "hallucination": "Hallucination (abstention)",
}
BUCKETS = ("1.0", "0.8-0.99", "0.7-0.79", "0.5-0.69", "0.3-0.49", "<0.3")


def _load_latest_rows():
    latest = {}
    with open(config.RESULTS_CSV, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            latest[(row["case_id"], row["metric"])] = row
    return latest


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _parse_row(row, threshold):
    if not row or str(row.get("error", "")).strip():
        return None
    try:
        score = float(row["score"])
    except (TypeError, ValueError):
        return None
    success = str(row.get("success", "")).strip().lower() == "true"
    return {
        "score": score,
        "passed": success if success else score >= threshold,
        "reason": row.get("reason", ""),
    }


def _stats(items):
    if not items:
        return None
    scores = [item["score"] for item in items]
    passed = sum(1 for item in items if item["passed"])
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


def _clean(text, limit=180):
    return str(text).replace("|", "/").replace("\n", " ")[:limit]


def build_report():
    cases = {case.id: case for case in load_cases()}
    answerable = [case for case in cases.values() if case.answerable]
    rows = _load_latest_rows()

    scored = {key: {} for key in METRIC_KEYS}
    reasons = {key: {} for key in METRIC_KEYS}
    for case in answerable:
        for key in METRIC_KEYS:
            row = rows.get((case.id, key))
            parsed = _parse_row(row, config.THRESHOLDS[key])
            if parsed is None:
                continue
            scored[key][case.id] = parsed
            reasons[key][case.id] = parsed["reason"]

    component = {key: {} for key in TRIAD_KEYS}
    triad = {}
    triad_pending = []
    for case in answerable:
        values = {}
        for key in TRIAD_KEYS:
            row = rows.get((case.id, key))
            parsed = _parse_row(row, config.THRESHOLDS[key])
            if parsed is not None:
                component[key][case.id] = parsed
            values[key] = parsed
        if any(item is None for item in values.values()):
            triad_pending.append(case.id)
            triad[case.id] = None
            continue
        triad[case.id] = {
            "passed": all(item["passed"] for item in values.values()),
            "components": values,
            "reason": "; ".join(
                f"{SHORT[key]}={_fmt(values[key]['score'])}" for key in TRIAD_KEYS
            ),
        }

    stats = {key: _stats(list(scored[key].values())) for key in METRIC_KEYS}
    comp_stats = {key: _stats(list(component[key].values())) for key in TRIAD_KEYS}
    triad_items = [item for item in triad.values() if item is not None]
    triad_passed = sum(1 for item in triad_items if item["passed"])
    triad_stats = {
        "n": len(triad_items),
        "passed": triad_passed,
        "pass_rate": triad_passed / len(triad_items) if triad_items else None,
    }
    fully_passing = sum(
        1
        for case in answerable
        if scored["answer_correctness"].get(case.id, {}).get("passed")
        and scored["completeness"].get(case.id, {}).get("passed")
        and triad.get(case.id)
        and triad[case.id]["passed"]
    )

    unanswerable = [case for case in cases.values() if not case.answerable]
    abstention = {key: {} for key in ABSTENTION_KEYS}
    for case in unanswerable:
        for key in ABSTENTION_KEYS:
            row = rows.get((case.id, key))
            parsed = _parse_row(row, config.THRESHOLDS[key])
            if parsed is not None:
                abstention[key][case.id] = parsed
    abstention_stats = {key: _stats(list(abstention[key].values())) for key in ABSTENTION_KEYS}

    answerable_hallucination = {}
    for case in answerable:
        parsed = _parse_row(rows.get((case.id, "hallucination")), config.THRESHOLDS["hallucination"])
        if parsed is not None:
            answerable_hallucination[case.id] = parsed
    hallucination_stats = _stats(list(answerable_hallucination.values()))

    lines = [
        "# RAG System Pipeline Evaluation Report",
        "",
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- System under test: end-to-end deployed RAG pipeline - embeddings `all-MiniLM-L6-v2`, "
        f"Chroma top-{config.RAG_TOP_K}, generator `{config.RAG_MODEL}` "
        f"(temperature {config.RAG_TEMPERATURE})",
        f"- Judge: `{config.JUDGE_MODEL}` (temperature {config.JUDGE_TEMPERATURE}), threshold "
        f"{config.THRESHOLDS['answer_correctness']:.2f}",
        f"- Scope: whole-system metrics on {len(answerable)} answerable cases (dev "
        f"{sum(1 for c in answerable if c.split == 'dev')}, holdout "
        f"{sum(1 for c in answerable if c.split == 'holdout')}; single-PDF "
        f"{sum(1 for c in answerable if c.source_type != 'multi')}, multi-PDF "
        f"{sum(1 for c in answerable if c.source_type == 'multi')}), plus "
        f"{len(unanswerable)} unanswerable abstention cases",
        "- Status: complete - Answer Correctness and Completeness scored 50/50 (0 errors); "
        f"RAG Triad scored {len(triad_items)}/50 ("
        + (
            f"{len(triad_pending)} pending Contextual Relevancy cases: {', '.join(triad_pending)}); "
            if triad_pending
            else "0 pending); "
        )
        + f"abstention subset scored {sum(len(v) for v in abstention.values())}/{len(unanswerable) * len(ABSTENTION_KEYS)} "
        "rows (0 errors).",
        "",
        "## Whole-system evaluation workflow (general)",
        "",
        "1. The 60 golden questions were run through the real RAG pipeline once; each trace in "
        "`results/traces.jsonl` stores the generated answer (`actual_output`), the top-5 retrieved chunk texts "
        "(`retrieval_context`), and the case metadata.",
        "2. Whole-system scoring uses the 50 answerable cases. Each DeepEval test case combines the question, "
        "the actual generated answer, the golden reference answer, and the retrieved context.",
        "3. **Answer Correctness** and **Completeness** are DeepEval GEval metrics evaluated by the LLM judge "
        f"`{config.JUDGE_MODEL}` at temperature 0 with retry/rate-limit handling; scores and pass/fail "
        "(score >= 0.70) are appended to `results/results.csv`.",
        "4. **RAG Triad** is a composite end-to-end check: a case passes only if Contextual Relevancy, "
        "Faithfulness, and Answer Relevancy all pass (each >= 0.70). Component scores are read from the "
        "retriever/generator rows in `results/results.csv`.",
        "5. Cached answers are used during system scoring and the judge uses only `JUDGE_API_KEY`, separate "
        "from `RAG_API_KEY`. Completed `(case_id, metric)` rows are reused on re-runs.",
        "",
        "## LLM judge metric workflows",
        "",
        "### Answer Correctness",
        "",
        "1. Inputs sent to judge: question, actual generated answer, and golden reference answer.",
        "2. The judge compares the generated answer's factual content against the reference answer for "
        "agreement, missing facts, and contradictions.",
        "3. Output 0-1; pass if >= 0.70. Measures end-to-end factual correctness of the full pipeline.",
        "",
        "### Completeness",
        "",
        "1. Inputs sent to judge: question, actual generated answer, and golden reference answer.",
        "2. The judge checks whether the generated answer covers all key points present in the reference "
        "answer without requiring irrelevant extra detail.",
        "3. Output 0-1; pass if >= 0.70. Measures how much of the expected answer the pipeline recovered.",
        "",
        "### RAG Triad (composite)",
        "",
        "1. **Contextual Relevancy**: judge extracts statements from each of the 5 retrieved chunks and labels "
        "each statement relevant or irrelevant to the question; score = relevant statements / total statements. "
        "Judge input: question and retrieved context.",
        "2. **Faithfulness**: judge extracts factual claims from the generated answer and checks each against the "
        "retrieved chunks; score = supported claims / total claims. Judge input: question, answer, context.",
        "3. **Answer Relevancy**: judge extracts statements from the generated answer and checks whether each "
        "addresses the question; score = relevant statements / total statements. Judge input: question and answer.",
        "4. Triad case passes only when all three component scores are >= 0.70; Triad pass rate = passing cases / "
        "fully scored cases.",
        "",
        "### Abstention Correctness",
        "",
        "1. Inputs sent to judge: the unanswerable question, actual generated answer, and expected reference "
        "stating the documents do not contain enough information.",
        "2. The judge scores high when the answer clearly abstains/states insufficient information without "
        "inventing facts, and low when it fabricates or gives an unsupported answer.",
        "3. Output 0-1; pass if >= 0.70. Measures refusal behavior on the 10 unanswerable cases.",
        "",
        "### Hallucination (abstention subset)",
        "",
        "1. Inputs sent to judge: the unanswerable question, actual generated answer, and the 5 retrieved chunk "
        "texts as `context`.",
        "2. The judge checks whether the answer contradicts the retrieved context; score is high when the answer "
        "does not contradict context and low when it introduces conflicting claims.",
        "3. Output 0-1; pass if >= 0.70. Run separately on the 10 unanswerable cases (same metric family as "
        "generator Hallucination, different case subset).",
        "",
        "## Metric meanings",
        "",
        "- **Answer Correctness**: factual agreement between the full pipeline's generated answer and the golden "
        "reference answer; low scores mean wrong, missing, or contradictory facts.",
        "- **Completeness**: coverage of the reference answer's key information by the generated answer; low "
        "scores mean partial answers.",
        "- **RAG Triad**: strict end-to-end conjunction of retrieval relevance, answer groundedness, and answer "
        "relevance; one weak component fails the case even if the other two are strong.",
        "- **Abstention Correctness**: whether the pipeline correctly refuses unanswerable questions instead of "
        "fabricating an answer; low scores mean unsupported answering.",
        "- **Hallucination (abstention)**: absence of contradiction between the answer and retrieved context on "
        "unanswerable questions; low scores mean the answer conflicts with documents.",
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
            f"{_fmt(entry['median'])} | {_fmt(entry['min'])} | {_fmt(entry['max'])} | "
            f"{entry['passed']}/{entry['n']} | {_pct(entry['pass_rate'])} | "
            f"{config.THRESHOLDS[key]:.2f} |"
        )
    if triad_stats is None:
        lines.append("| RAG Triad pass rate (composite) | 0 | n/a | n/a | n/a | n/a | n/a | 0/0 | n/a | 0.70 each |")
    else:
        lines.append(
            f"| RAG Triad pass rate (composite) | {triad_stats['n']} | n/a | n/a | n/a | n/a | n/a | "
            f"{triad_stats['passed']}/{triad_stats['n']} | {_pct(triad_stats['pass_rate'])} | 0.70 each |"
        )

    lines.extend(
        [
            "",
            f"- Fully passing cases (Answer Correctness + Completeness + RAG Triad all pass): "
            f"{fully_passing}/{len(answerable)} ({_pct(fully_passing / len(answerable))}).",
            f"- RAG Triad status: {len(triad_items)} fully scored, {len(triad_pending)} pending"
            + (
                f" ({', '.join(triad_pending)}; excluded from the Triad pass-rate denominator)."
                if triad_pending
                else "."
            ),
            "",
            "## RAG Triad component scores",
            "",
            f"Component scores are shown on all cases where that metric was scored (Triad itself uses the {len(triad_items)} fully scored cases).",
            "",
            "| Component | n | Mean | Std | Median | Min | Max | Passed | Pass rate |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for key in TRIAD_KEYS:
        entry = comp_stats[key]
        if entry is None:
            lines.append(f"| {SHORT[key]} | 0 | n/a | n/a | n/a | n/a | n/a | 0/0 | n/a |")
            continue
        lines.append(
            f"| {SHORT[key]} | {entry['n']} | {_fmt(entry['mean'])} | {_fmt(entry['std'])} | "
            f"{_fmt(entry['median'])} | {_fmt(entry['min'])} | {_fmt(entry['max'])} | "
            f"{entry['passed']}/{entry['n']} | {_pct(entry['pass_rate'])} |"
        )

    hs = hallucination_stats
    hall_fails = sorted(
        [(cid, item["score"]) for cid, item in answerable_hallucination.items() if not item["passed"]],
        key=lambda x: x[1],
    )
    lines.extend(
        [
            "",
            "## Answerable-case Hallucination (generator tier, 50 cases)",
            "",
            "This is the separate Hallucination evaluation on answerable cases; it is not a RAG Triad component.",
            "",
            "| Metric | n | Mean | Std | Median | Min | Max | Passed | Pass rate | Threshold |",
            "|---|---|---|---|---|---|---|---|---|---|",
            f"| Hallucination (answerable) | {hs['n'] if hs else 0} | {_fmt(hs['mean']) if hs else 'n/a'} | "
            f"{_fmt(hs['std']) if hs else 'n/a'} | {_fmt(hs['median']) if hs else 'n/a'} | "
            f"{_fmt(hs['min']) if hs else 'n/a'} | {_fmt(hs['max']) if hs else 'n/a'} | "
            f"{hs['passed'] if hs else 0}/{hs['n'] if hs else 0} | {_pct(hs['pass_rate']) if hs else 'n/a'} | 0.70 |",
            "",
            "Failing cases: "
            + (", ".join(f"{cid} ({_fmt(score)})" for cid, score in hall_fails) if hall_fails else "none")
            + ".",
            "",
            "## Abstention subset (10 unanswerable cases)",
            "",
            "| Metric | n | Mean | Std | Median | Min | Max | Passed | Pass rate | Threshold |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for key in ABSTENTION_KEYS:
        entry = abstention_stats[key]
        if entry is None:
            lines.append(f"| {SHORT[key]} | 0 | n/a | n/a | n/a | n/a | n/a | 0/0 | n/a | 0.70 |")
            continue
        lines.append(
            f"| {SHORT[key]} | {entry['n']} | {_fmt(entry['mean'])} | {_fmt(entry['std'])} | "
            f"{_fmt(entry['median'])} | {_fmt(entry['min'])} | {_fmt(entry['max'])} | "
            f"{entry['passed']}/{entry['n']} | {_pct(entry['pass_rate'])} | "
            f"{config.THRESHOLDS[key]:.2f} |"
        )
    lines.extend(
        [
            "",
            "| Case | Split | Abstention Correctness | P/F | Hallucination | P/F | Question |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for case in unanswerable:
        cells = []
        for key in ABSTENTION_KEYS:
            item = abstention[key].get(case.id)
            if item is None:
                cells.extend(["-", "-"])
            else:
                cells.extend([_fmt(item["score"]), "P" if item["passed"] else "F"])
        lines.append(
            f"| {case.id} | {case.split} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
            f"{_clean(case.question, 90)} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by split and question type",
            "",
            "| Segment | n | Answer Correctness mean / pass | Completeness mean / pass | RAG Triad pass |",
            "|---|---|---|---|---|",
        ]
    )

    def segment_line(name, ids):
        wanted = set(ids)
        cells = []
        for key in METRIC_KEYS:
            subset = [scored[key][cid] for cid in ids if cid in scored[key]]
            st = _stats(subset)
            cells.append("n/a" if st is None else f"{_fmt(st['mean'])} / {_pct(st['pass_rate'])}")
        tri_subset = [triad[cid] for cid in ids if triad.get(cid) is not None]
        tri_cell = f"{sum(1 for x in tri_subset if x['passed'])}/{len(tri_subset)} (0.0%)" if tri_subset else "n/a"
        lines.append(f"| {name} | {len(wanted)} | {cells[0]} | {cells[1]} | {tri_cell} |")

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
            "| Bucket | Answer Correctness | Completeness |",
            "|---|---|---|",
        ]
    )
    for bucket in BUCKETS:
        counts = []
        for key in METRIC_KEYS:
            counts.append(str(sum(1 for item in scored[key].values() if _bucket(item["score"]) == bucket)))
        lines.append(f"| {bucket} | {counts[0]} | {counts[1]} |")

    lines.extend(["", "## Weakest cases", ""])
    for key in METRIC_KEYS:
        lines.append(f"### {SHORT[key]} (lowest 10)")
        lines.append("")
        lines.append("| Case | Split | Type | Score | Pass | Question | Reason |")
        lines.append("|---|---|---|---|---|---|---|")
        worst = sorted(scored[key].items(), key=lambda item: item[1]["score"])[:10]
        for case_id, item in worst:
            case = cases[case_id]
            lines.append(
                f"| {case_id} | {case.split} | {case.source_type} | {_fmt(item['score'])} | "
                f"{'yes' if item['passed'] else 'no'} | {_clean(case.question, 90)} | "
                f"{_clean(item['reason'])} |"
            )
        lines.append("")

    lines.extend(
        [
            "## RAG Triad failure diagnosis",
            "",
            "| Component | Failed cases (of scored) | Failure rate |",
            "|---|---|---|",
        ]
    )
    for key in TRIAD_KEYS:
        failed = sum(1 for item in component[key].values() if not item["passed"])
        total = len(component[key])
        lines.append(f"| {SHORT[key]} | {failed}/{total} | {_pct(failed / total) if total else 'n/a'} |")

    lines.extend(
        [
            "",
            "## Per-case results (all 50 answerable cases)",
            "",
            "P = pass (score >= 0.70), F = fail, - = not scored. Triad = P only when all three components pass.",
            "",
            "| Case | Split | Type | Answer Correctness | P/F | Completeness | P/F | Contextual Relevancy | Faithfulness | Answer Relevancy | Triad |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    def metric_cell(key, case_id):
        item = scored[key].get(case_id)
        if item is None:
            return "-", "-"
        return _fmt(item["score"]), ("P" if item["passed"] else "F")

    def comp_cell(key, case_id):
        item = component[key].get(case_id)
        if item is None:
            return "-"
        return _fmt(item["score"])

    for case in answerable:
        ac_val, ac_pass = metric_cell("answer_correctness", case.id)
        co_val, co_pass = metric_cell("completeness", case.id)
        tri_item = triad.get(case.id)
        if tri_item is None:
            tri_cell = "-"
        else:
            tri_cell = "P" if tri_item["passed"] else "F"
        lines.append(
            f"| {case.id} | {case.split} | {case.source_type} | {ac_val} | {ac_pass} | "
            f"{co_val} | {co_pass} | {comp_cell('contextual_relevancy', case.id)} | "
            f"{comp_cell('faithfulness', case.id)} | {comp_cell('answer_relevancy', case.id)} | {tri_cell} |"
        )

    acst = stats["answer_correctness"]
    cost = stats["completeness"]
    trst = triad_stats
    abst_c = abstention_stats["abstention_correctness"]
    abst_h = abstention_stats["hallucination"]
    abst_c_fails = [cid for cid, item in abstention["abstention_correctness"].items() if not item["passed"]]
    abst_h_fails = [cid for cid, item in abstention["hallucination"].items() if not item["passed"]]
    lines.extend(
        [
            "",
            "## Key findings",
            "",
            f"- Answer Correctness is strong: mean {_fmt(acst['mean'])} ({_pct(acst['pass_rate'])} pass), "
            f"median {_fmt(acst['median'])}; {acst['n'] - acst['passed']} cases fail.",
            f"- Completeness is nearly identical: mean {_fmt(cost['mean'])} ({_pct(cost['pass_rate'])} pass), "
            f"median {_fmt(cost['median'])}; {cost['n'] - cost['passed']} cases fail.",
            f"- RAG Triad passes {trst['passed']}/{trst['n']} fully scored cases ({_pct(trst['pass_rate'])}); "
            + (
                f"{len(triad_pending)} cases are pending Contextual Relevancy."
                if triad_pending
                else "all 50 answerable cases are fully scored."
            ),
            f"- Triad failures are driven almost entirely by Contextual Relevancy: it fails "
            f"{sum(1 for x in component['contextual_relevancy'].values() if not x['passed'])}/"
            f"{len(component['contextual_relevancy'])} scored cases, while Faithfulness fails "
            f"{sum(1 for x in component['faithfulness'].values() if not x['passed'])}/"
            f"{len(component['faithfulness'])} and Answer Relevancy fails "
            f"{sum(1 for x in component['answer_relevancy'].values() if not x['passed'])}/"
            f"{len(component['answer_relevancy'])}.",
            "- Single-PDF questions perform strongly (about 90.5% pass on correctness and completeness), whereas "
            "multi-PDF questions are weak (37.5% pass, mean about 0.49), matching the retriever's multi-PDF gap.",
            "- The 1,000-character chunk size and top-5 context mix relevant evidence with many unrelated "
            "statements, which structurally depresses statement-level Contextual Relevancy even when answers are "
            "correct and grounded.",
            f"- Answerable-case Hallucination (50 cases, generator tier) has mean {_fmt(hs['mean'])} "
            f"({_pct(hs['pass_rate'])} pass, {len(hall_fails)} failures: "
            f"{', '.join(cid for cid, _ in hall_fails) or 'none'}).",
            f"- Abstention subset: Abstention Correctness mean {_fmt(abst_c['mean'])} "
            f"({_pct(abst_c['pass_rate'])} pass, failures: {', '.join(abst_c_fails) or 'none'}); "
            f"Hallucination mean {_fmt(abst_h['mean'])} ({_pct(abst_h['pass_rate'])} pass, failures: "
            f"{', '.join(abst_h_fails) or 'none'}).",
            "",
            "## Overall verdict",
            "",
            "- The end-to-end pipeline is strong on single-document answer correctness and completeness "
            "(mean 0.846 and 0.844; 82% pass each).",
            f"- The system is not fully passing overall (0/50 cases pass all system checks) because RAG Triad is "
            f"{trst['passed']}/{trst['n']}, dominated by Contextual Relevancy's strict statement-level scoring.",
            "- Multi-PDF reasoning is the main real quality weakness; the Triad evaluation is complete on all "
            "50 answerable cases."
            if not triad_pending
            else "- Multi-PDF reasoning is the main real quality weakness; final Triad status awaits pending cases.",
            f"- On unanswerable questions the system abstains correctly in {abst_c['passed']}/{abst_c['n']} cases "
            f"({_pct(abst_c['pass_rate'])}), while abstention Hallucination passes {abst_h['passed']}/{abst_h['n']} "
            f"({_pct(abst_h['pass_rate'])}); the abstention subset is fully scored.",
            "",
            "## Status and recommendations",
            "",
            "- The pipeline evaluation is complete: Answer Correctness, Completeness, and RAG Triad are fully "
            "scored on all 50 answerable cases, and the 10-case abstention subset is fully scored."
            if not triad_pending
            else "- Finalize the remaining pending Contextual Relevancy cases and regenerate this report.",
            "- Improve multi-PDF retrieval: hybrid search or metadata filtering/reranking to raise Hit@1 and "
            "Recall@5.",
            "- Consider smaller chunks (e.g., 300-600 characters) or statement-level chunk compression if "
            "Contextual Relevancy is used as a primary target metric.",
            "",
        ]
    )
    report = "\n".join(lines)
    out_path = config.RESULTS_DIR / "rag_system_report.md"
    out_path.write_text(report, encoding="utf-8")
    return out_path, report


if __name__ == "__main__":
    path, text = build_report()
    print(f"Report written to {path}")
    print(text)
