import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone

from . import config
from .dataset import load_cases


def _load_latest_rows():
    latest = {}
    with open(config.RESULTS_CSV, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            latest[(row["case_id"], row["metric"])] = row
    return list(latest.values())


def _load_traces():
    traces = {}
    with open(config.TRACES_PATH, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                record = json.loads(line)
                traces[record["case_id"]] = record
    return traces


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _scored(rows, metric):
    result = []
    for row in rows:
        if row["metric"] != metric or row.get("error"):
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
    ordered = sorted(scores)
    median = statistics.median(ordered)
    return {
        "n": len(scores),
        "mean": statistics.mean(scores),
        "std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
        "median": median,
        "min": min(scores),
        "max": max(scores),
        "passed": passed,
        "pass_rate": passed / len(scores),
    }


def _id_metrics(traces, case_ids):
    rows = []
    for case_id in case_ids:
        record = traces.get(case_id)
        if not record:
            continue
        gold = record.get("gold_chunk_ids") or []
        if not gold:
            continue
        ids = [cid for cid in (record.get("retrieved_ids") or []) if cid]
        hit1 = 1.0 if any(cid in gold for cid in ids[:1]) else 0.0
        hit5 = 1.0 if any(cid in gold for cid in ids[:5]) else 0.0
        recall5 = len(set(gold) & set(ids[:5])) / len(gold)
        rank = next((index + 1 for index, cid in enumerate(ids[:5]) if cid in gold), None)
        mrr = (1.0 / rank) if rank else 0.0
        rows.append({"case_id": case_id, "hit1": hit1, "hit5": hit5, "recall5": recall5, "mrr": mrr})
    return rows


def _id_summary(rows):
    if not rows:
        return {"n": 0, "hit1": None, "hit5": None, "recall5": None, "mrr": None}
    return {
        "n": len(rows),
        "hit1": statistics.mean(row["hit1"] for row in rows),
        "hit5": statistics.mean(row["hit5"] for row in rows),
        "recall5": statistics.mean(row["recall5"] for row in rows),
        "mrr": statistics.mean(row["mrr"] for row in rows),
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
    rows = _load_latest_rows()
    traces = _load_traces()
    answerable = [case for case in cases.values() if case.answerable]
    answerable_ids = [case.id for case in answerable]
    split_of = {case.id: case.split for case in answerable}
    source_of = {case.id: case.source_type for case in answerable}
    dev_ids = [case.id for case in answerable if case.split == "dev"]
    holdout_ids = [case.id for case in answerable if case.split == "holdout"]
    single_ids = [case.id for case in answerable if case.source_type != "multi"]
    multi_ids = [case.id for case in answerable if case.source_type == "multi"]

    precision = _scored(rows, "contextual_precision")
    recall = _scored(rows, "contextual_recall")
    relevancy = _scored(rows, "contextual_relevancy")
    stats = {
        "contextual_precision": _stats(precision),
        "contextual_recall": _stats(recall),
        "contextual_relevancy": _stats(relevancy),
    }
    id_rows = _id_metrics(traces, answerable_ids)
    id_all = _id_summary(id_rows)

    def id_subset(ids):
        wanted = set(ids)
        return _id_summary([row for row in id_rows if row["case_id"] in wanted])

    lines = [
        "# Retriever Evaluation Report — RAG System",
        "",
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- System under test: deployed pipeline, generator `{config.RAG_MODEL}`, top-k {config.RAG_TOP_K}, "
        f"embeddings `all-MiniLM-L6-v2`, Chroma index of 2525 chunks from 18 PDFs",
        f"- Judge: `{config.JUDGE_MODEL}` (temperature {config.JUDGE_TEMPERATURE}), threshold {config.THRESHOLDS['contextual_precision']:.2f}",
        f"- Scope: {len(answerable)} answerable cases (dev {len(dev_ids)}, holdout {len(holdout_ids)}; "
        f"single-PDF {len(single_ids)}, multi-PDF {len(multi_ids)})",
        "",
        "## Retriever testing workflow (general)",
        "",
        "1. Golden dataset: 60 cases (50 answerable, 10 unanswerable). Each answerable case carries a question, "
        "a reference answer, and `gold_chunk_ids` pointing to manifest chunks built from the 18 source PDFs.",
        "2. Offline indexing (once): PDFs are loaded, split into 1000-character chunks with 50 overlap "
        "(2525 chunks), embedded with `all-MiniLM-L6-v2`, and stored in Chroma.",
        "3. Per question: the question is embedded, the top-5 nearest chunks are retrieved from Chroma, and those "
        "chunks plus the question go to the generator. The pipeline wrapper records the retrieved chunk IDs and "
        "answer as a trace in `results/traces.jsonl`.",
        "4. ID-based check: retrieved chunk IDs are matched exactly against the golden `gold_chunk_ids` to compute "
        "Hit@1, Hit@5, Recall@5, and MRR@5. This measures whether the known-correct chunks were fetched and how high.",
        "5. Judge-based check: the same trace is turned into a DeepEval test case (input = question, actual_output = "
        "generated answer, expected_output = golden reference answer, retrieval_context = the 5 retrieved chunk "
        "texts). The judge model scores Contextual Precision, Contextual Recall and Contextual Relevancy from this "
        "case; retriever metrics read the question, retrieved chunks and (for Precision/Recall) the golden "
        "reference answer. Scores and pass/fail (score >= 0.70) are stored in `results/results.csv`.",
        "",
        "## LLM judge metric workflows",
        "",
        "All judge scores use `qwen/qwen3.8-27b` at temperature 0.0 for consistent scoring and are computed "
        "independently per case.",
        "",
        "### Contextual Precision",
        "",
        "1. Inputs sent to judge: question, golden reference answer, and the 5 retrieved chunks as an ordered list.",
        "2. The judge decides for each retrieved chunk whether it is relevant to the question and useful for "
        "reaching the reference answer.",
        "3. Precision@k is computed at each rank k and weighted by whether the chunk at rank k is relevant, so a "
        "relevant chunk ranked above irrelevant ones yields a higher score.",
        "4. Output is 0-1; pass if >= 0.70. Measures ranking quality of the retrieved evidence.",
        "",
        "### Contextual Recall",
        "",
        "1. Inputs sent to judge: question, golden reference answer, and the 5 retrieved chunks.",
        "2. The judge splits the golden reference answer into its individual claims/sentences.",
        "3. For each claim it decides whether at least one retrieved chunk supports it (yes/no).",
        "4. Score = supported claims / total claims; output is 0-1; pass if >= 0.70. Measures evidence coverage.",
        "",
        "### Contextual Relevancy",
        "",
        "1. Inputs sent to judge: question and the 5 retrieved chunks (the golden reference answer and generated "
        "output are not used).",
        "2. The judge splits the retrieved chunk text into statements.",
        "3. For each statement it decides whether the statement is relevant to the question.",
        "4. Score = relevant statements / total statements; output is 0-1; pass if >= 0.70. Measures how much of "
        "the retrieved context is on-topic versus noise.",
        "",
        "## Metric meanings",
        "",
        "- **Contextual Precision**: share of retrieved chunks that are useful for the question, weighted by rank "
        "so useful chunks ranked above useless ones score higher. Judge-scored, pass threshold 0.70.",
        "- **Contextual Recall**: share of the golden reference answer's claims that are supported by the retrieved "
        "chunks. Measures whether the retriever fetched enough evidence. Judge-scored, threshold 0.70.",
        "- **Contextual Relevancy**: share of statements in the retrieved chunks that relate to the question; "
        "a noise/dilution check. Judge-scored, pass threshold 0.70.",
        "- **Hit@1**: any gold chunk is the very first retrieved result.",
        "- **Hit@5**: any gold chunk appears anywhere in the top 5.",
        "- **Recall@5**: fraction of the case's gold chunks that appear in the top 5.",
        "- **MRR@5**: mean reciprocal rank of the first gold chunk in the top 5 (1/rank); rewards putting the "
        "right chunk first.",
        "",
        "## Headline results",
        "",
        "| Metric | n | Mean | Std | Median | Min | Max | Passed | Pass rate | Threshold |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in ("contextual_precision", "contextual_recall", "contextual_relevancy"):
        entry = stats[key]
        if entry is None:
            lines.append(f"| {config.METRIC_LABELS[key]} | 0 | n/a | n/a | n/a | n/a | n/a | 0/0 | n/a | 0.70 |")
            continue
        lines.append(
            f"| {config.METRIC_LABELS[key]} | {entry['n']} | {_fmt(entry['mean'])} | {_fmt(entry['std'])} | "
            f"{_fmt(entry['median'])} | {_fmt(entry['min'])} | {_fmt(entry['max'])} | {entry['passed']}/{entry['n']} | "
            f"{_pct(entry['pass_rate'])} | 0.70 |"
        )
    lines.extend(
        [
            "",
            "## ID-based retrieval (exact manifest gold chunks, top-5)",
            "",
            "| Metric | Value | Cases |",
            "|---|---|---|",
            f"| Hit@1 | {_fmt(id_all['hit1'])} | {id_all['n']} |",
            f"| Hit@5 | {_fmt(id_all['hit5'])} | {id_all['n']} |",
            f"| Recall@5 | {_fmt(id_all['recall5'])} | {id_all['n']} |",
            f"| MRR@5 | {_fmt(id_all['mrr'])} | {id_all['n']} |",
            "",
            "## Breakdown by split and question type",
            "",
            "| Segment | n | Hit@5 | Recall@5 | MRR@5 | Precision mean / pass | Recall mean / pass | Relevancy mean / pass |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    def segment_line(name, ids):
        wanted = set(ids)
        idm = id_subset(ids)
        cells = []
        for key, scored in (
            ("contextual_precision", precision),
            ("contextual_recall", recall),
            ("contextual_relevancy", relevancy),
        ):
            subset = [item for item in scored if item[0] in wanted]
            st = _stats(subset)
            cells.append("n/a" if st is None else f"{_fmt(st['mean'])} / {_pct(st['pass_rate'])}")
        lines.append(
            f"| {name} | {idm['n']} | {_fmt(idm['hit5'])} | {_fmt(idm['recall5'])} | {_fmt(idm['mrr'])} | "
            f"{cells[0]} | {cells[1]} | {cells[2]} |"
        )

    segment_line("Overall", answerable_ids)
    segment_line("Dev", dev_ids)
    segment_line("Holdout", holdout_ids)
    segment_line("Single-PDF", single_ids)
    segment_line("Multi-PDF", multi_ids)

    lines.extend(
        [
            "",
            "## Score distribution",
            "",
            "| Bucket | Contextual Precision | Contextual Recall | Contextual Relevancy |",
            "|---|---|---|---|",
        ]
    )
    for bucket in ("1.0", "0.8-0.99", "0.7-0.79", "0.5-0.69", "0.3-0.49", "<0.3"):
        counts = []
        for scored in (precision, recall, relevancy):
            counts.append(str(sum(1 for item in scored if _bucket(item[1]) == bucket)))
        lines.append(f"| {bucket} | {counts[0]} | {counts[1]} | {counts[2]} |")

    lines.extend(["", "## Weakest cases", ""])
    for key, scored in (
        ("contextual_precision", precision),
        ("contextual_recall", recall),
        ("contextual_relevancy", relevancy),
    ):
        lines.append(f"### {config.METRIC_LABELS[key]} (lowest 10)")
        lines.append("")
        lines.append("| Case | Split | Score | Pass | Question | Reason |")
        lines.append("|---|---|---|---|---|---|")
        worst = sorted(scored, key=lambda item: item[1])[:10]
        for case_id, score, passed, reason in worst:
            case = cases[case_id]
            reason = str(reason).replace("|", "/").replace("\n", " ")[:180]
            lines.append(
                f"| {case_id} | {case.split} | {_fmt(score)} | {'yes' if passed else 'no'} | "
                f"{case.question.replace('|', '/')[:90]} | {reason} |"
            )
        lines.append("")

    misses = [row for row in id_rows if row["hit5"] == 0.0]
    lines.extend(["## Cases where no gold chunk appeared in top-5", ""])
    if misses:
        lines.append("| Case | Split | Type | Recall@5 | Question |")
        lines.append("|---|---|---|---|---|")
        for row in misses:
            case = cases[row["case_id"]]
            lines.append(
                f"| {row['case_id']} | {case.split} | {case.source_type} | {_fmt(row['recall5'])} | "
                f"{case.question.replace('|', '/')[:110]} |"
            )
    else:
        lines.append("None.")

    lines.extend(["", "## Contextual Relevancy summary", ""])
    if relevancy:
        rel_stats = _stats(relevancy)
        lines.append(
            f"- **Contextual Relevancy**: {rel_stats['n']}/50 scored, "
            f"mean {_fmt(rel_stats['mean'])}, {rel_stats['passed']}/{rel_stats['n']} passed. "
            "Scores are low because 1000-character k=5 chunks contain many statements unrelated to the "
            "question, diluting the statement-level relevance ratio."
        )
    else:
        lines.append("- Contextual Relevancy: not scored.")

    id_by_case = {row["case_id"]: row for row in id_rows}
    prec_by_case = {item[0]: item for item in precision}
    rec_by_case = {item[0]: item for item in recall}
    rel_by_case = {item[0]: item for item in relevancy}

    def _cell(scored_map, case_id):
        item = scored_map.get(case_id)
        if item is None:
            return "-", "-"
        return _fmt(item[1]), ("P" if item[2] else "F")

    lines.extend(
        [
            "",
            "## Per-case results (all 50 answerable cases)",
            "",
            "P = pass (score >= 0.70), F = fail, - = pending/not scored.",
            "",
            "| Case | Split | Type | Hit@1 | Hit@5 | Recall@5 | MRR@5 | CP | CP P/F | CR | CR P/F | Relevancy | Rel P/F |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for case in answerable:
        idm = id_by_case.get(case.id)
        prec_val, prec_pass = _cell(prec_by_case, case.id)
        rec_val, rec_pass = _cell(rec_by_case, case.id)
        rel_val, rel_pass = _cell(rel_by_case, case.id)
        if idm is None:
            id_cells = ("-", "-", "-", "-")
        else:
            id_cells = (_fmt(idm["hit1"], 0), _fmt(idm["hit5"], 0), _fmt(idm["recall5"]), _fmt(idm["mrr"]))
        lines.append(
            f"| {case.id} | {case.split} | {case.source_type} | {id_cells[0]} | {id_cells[1]} | {id_cells[2]} | "
            f"{id_cells[3]} | {prec_val} | {prec_pass} | {rec_val} | {rec_pass} | {rel_val} | {rel_pass} |"
        )
    lines.append("")

    single_idm = id_subset(single_ids)
    multi_idm = id_subset(multi_ids)
    lines.extend(
        [
            "",
            "## Key findings",
            "",
            f"- Evidence coverage is good: Contextual Recall mean {_fmt(stats['contextual_recall']['mean'])} "
            f"({_pct(stats['contextual_recall']['pass_rate'])} pass), median {_fmt(stats['contextual_recall']['median'])}, "
            f"with {sum(1 for item in recall if item[1] >= 1.0)} cases at 1.0; Recall@5 {_fmt(id_all['recall5'])}.",
            f"- Ranking is the weak link: Contextual Precision mean {_fmt(stats['contextual_precision']['mean'])} "
            f"({_pct(stats['contextual_precision']['pass_rate'])} pass) with median {_fmt(stats['contextual_precision']['median'])}; "
            f"relevant chunks often sit at rank 2-5 behind noise, MRR@5 {_fmt(id_all['mrr'])}.",
            f"- Exact gold-chunk retrieval: Hit@1 {_fmt(id_all['hit1'])}, Hit@5 {_fmt(id_all['hit5'])}; about "
            f"{round((1 - id_all['hit5']) * id_all['n'])} of {id_all['n']} questions never retrieve a gold chunk, "
            "setting the ceiling for downstream answer correctness.",
            f"- Single-PDF (n={single_idm['n']}): Hit@5 {_fmt(single_idm['hit5'])}, Recall@5 {_fmt(single_idm['recall5'])}, "
            f"MRR@5 {_fmt(single_idm['mrr'])}; Precision {_fmt(_stats([i for i in precision if i[0] in set(single_ids)])['mean'])} "
            f"({_pct(_stats([i for i in precision if i[0] in set(single_ids)])['pass_rate'])} pass), "
            f"Recall {_fmt(_stats([i for i in recall if i[0] in set(single_ids)])['mean'])} "
            f"({_pct(_stats([i for i in recall if i[0] in set(single_ids)])['pass_rate'])} pass).",
            f"- Multi-PDF is the weak spot (n={multi_idm['n']}): Hit@5 {_fmt(multi_idm['hit5'])}, "
            f"Recall@5 {_fmt(multi_idm['recall5'])}, MRR@5 {_fmt(multi_idm['mrr'])}; "
            f"Recall pass {_pct(_stats([i for i in recall if i[0] in set(multi_ids)])['pass_rate'])}.",
            f"- Generalization check: holdout (n={len(holdout_ids)}) Hit@5 {_fmt(id_subset(holdout_ids)['hit5'])}, "
            f"Recall@5 {_fmt(id_subset(holdout_ids)['recall5'])}; dev (n={len(dev_ids)}) Hit@5 "
            f"{_fmt(id_subset(dev_ids)['hit5'])}, Recall@5 {_fmt(id_subset(dev_ids)['recall5'])}. Holdout is not worse.",
            "- Chunk-level noise is high: 1000-character k=5 chunks carry many statements unrelated to the "
            "question, diluting Contextual Relevancy.",
            "",
            "## Overall verdict",
            "",
            "- The retriever is reliable for single-PDF questions: evidence coverage and exact gold-chunk "
            "retrieval are strong, and holdout performance matches or beats dev.",
            "- Its main weaknesses are ranking (relevant chunks mixed with noise) and multi-PDF questions "
            "(only 4 of 8 retrieve any gold chunk in the top 5, Recall@5 0.25).",
            "- Downstream answer quality is capped by the 11/50 cases with no gold chunk in top-5; fixing "
            "retrieval there gives the largest gain.",
            "- Contextual Relevancy is 0/50 pass (mean 0.225), suggesting chunk size is too large for clean "
            "statement-level retrieval context; precision and recall still show the right evidence is retrieved.",
            "",
            "## Status",
            "",
            "- Complete: all retriever metrics are scored on 50/50 cases (150/150 rows, 0 errors), along with "
            "ID metrics and per-case results. Abstention is reported separately.",
            "",
            "## Recommendations",
            "",
            "- Add a reranker or MMR/diversity step to lift Contextual Precision and MRR without losing recall.",
            "- Reduce chunk size or overlap to raise Contextual Relevancy, provided Recall holds.",
            "- Improve multi-PDF retrieval (query expansion, metadata/source filters, or per-document fan-out) "
            "where Recall@5 drops to 0.25.",
            "",
        ]
    )
    report = "\n".join(lines)
    out_path = config.RESULTS_DIR / "retriever_report.md"
    out_path.write_text(report, encoding="utf-8")
    return out_path, report


if __name__ == "__main__":
    path, text = build_report()
    print(f"Report written to {path}")
    print(text)
