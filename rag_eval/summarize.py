import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone

from . import config

TIER_ORDER = ["retriever", "generator", "system"]
TIER_TITLES = {
    "retriever": "Tier 1 — Retriever",
    "generator": "Tier 2 — Generator",
    "system": "Tier 3 — Whole RAG System",
    "abstention": "Abstention Subset (unanswerable)",
}


def load_rows():
    if not config.RESULTS_CSV.exists():
        return []
    latest = {}
    with open(config.RESULTS_CSV, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            latest[(row["case_id"], row["metric"])] = row
    return list(latest.values())


def load_traces():
    traces = {}
    if config.TRACES_PATH.exists():
        with open(config.TRACES_PATH, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    traces[record["case_id"]] = record
    return traces


def _as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _label(metric):
    return config.METRIC_LABELS.get(metric, metric)


def _metric_stats(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["metric"]].append(row)
    stats = {}
    for metric, items in grouped.items():
        scores = [score for score in (_as_float(row["score"]) for row in items) if score is not None]
        verdicts = [
            _as_bool(row["success"])
            for row in items
            if not row.get("error") and str(row["success"]).strip() != ""
        ]
        passed = sum(1 for verdict in verdicts if verdict)
        stats[metric] = {
            "n": len(items),
            "scored": len(scores),
            "mean": _mean(scores),
            "std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
            "passed": passed,
            "pass_n": len(verdicts),
            "pass_rate": (passed / len(verdicts)) if verdicts else None,
            "threshold": _as_float(items[0].get("threshold")),
            "errors": sum(1 for row in items if row.get("error")),
        }
    return stats


def _metric_table(metric_keys, stats, extra_rows=None):
    lines = [
        "| Metric | Mean | Std | Pass Rate | Passed/Total | Errors | Threshold |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in metric_keys:
        entry = stats.get(key)
        if entry is None:
            lines.append(f"| {_label(key)} | n/a | n/a | n/a | 0/0 | 0 | n/a |")
            continue
        lines.append(
            f"| {_label(key)} | {_fmt(entry['mean'])} | {_fmt(entry['std'])} | {_pct(entry['pass_rate'])} | "
            f"{entry['passed']}/{entry['pass_n']} | {entry['errors']} | {_fmt(entry['threshold'], 2)} |"
        )
    for row in extra_rows or []:
        lines.append(row)
    return lines


def _rag_triad(rows, case_ids):
    lookup = defaultdict(dict)
    for row in rows:
        if row["case_id"] in case_ids and row["metric"] in config.RAG_TRIAD and not row.get("error"):
            lookup[row["case_id"]][row["metric"]] = _as_bool(row["success"])
    passed = 0
    for case_id in case_ids:
        verdicts = lookup.get(case_id, {})
        if all(verdicts.get(metric) is True for metric in config.RAG_TRIAD):
            passed += 1
    total = len(case_ids)
    return {"passed": passed, "total": total, "pass_rate": (passed / total) if total else None}


def _fully_passing(rows, case_ids, metric_keys):
    lookup = defaultdict(dict)
    for row in rows:
        if row["case_id"] in case_ids and not row.get("error") and row["metric"] in metric_keys:
            lookup[row["case_id"]][row["metric"]] = _as_bool(row["success"])
    passed = sum(
        1 for case_id in case_ids if all(lookup.get(case_id, {}).get(metric) is True for metric in metric_keys)
    )
    total = len(case_ids)
    return {"passed": passed, "total": total, "pass_rate": (passed / total) if total else None}


def _id_retrieval(traces, case_ids):
    hits, recalls, mrrs = [], [], []
    for case_id in case_ids:
        record = traces.get(case_id)
        if not record:
            continue
        gold = record.get("gold_chunk_ids") or []
        if not gold:
            continue
        retrieved = [cid for cid in (record.get("retrieved_ids") or []) if cid]
        hits.append(1.0 if any(cid in gold for cid in retrieved) else 0.0)
        recalls.append(len(set(gold) & set(retrieved)) / len(gold))
        rank = next((index + 1 for index, cid in enumerate(retrieved) if cid in gold), None)
        mrrs.append((1.0 / rank) if rank else 0.0)
    return {
        "n": len(hits),
        "hit": _mean(hits),
        "recall": _mean(recalls),
        "mrr": _mean(mrrs),
    }


def _split_breakdown(rows, split_by_case, metric_keys):
    by_metric_split = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["metric"] in metric_keys:
            by_metric_split[row["metric"]][split_by_case.get(row["case_id"], "unknown")].append(row)
    lines = [
        "| Metric | Overall | Dev | Holdout |",
        "|---|---|---|---|",
    ]
    for key in metric_keys:
        cells = []
        for split in ("overall", "dev", "holdout"):
            if split == "overall":
                items = [row for chunk in by_metric_split[key].values() for row in chunk]
            else:
                items = by_metric_split[key].get(split, [])
            scores = [score for score in (_as_float(row["score"]) for row in items) if score is not None]
            verdicts = [
                _as_bool(row["success"])
                for row in items
                if not row.get("error") and str(row["success"]).strip() != ""
            ]
            passed = sum(1 for verdict in verdicts if verdict)
            rate = (passed / len(verdicts)) if verdicts else None
            cells.append(f"{_fmt(_mean(scores))} / {_pct(rate)}")
        lines.append(f"| {_label(key)} | " + " | ".join(cells) + " |")
    return lines


def _failure_rows(rows, limit=15):
    failed = [row for row in rows if str(row["success"]).strip().lower() == "false" or row.get("error")]
    failed.sort(key=lambda row: _as_float(row["score"]) if _as_float(row["score"]) is not None else -1.0)
    lines = [
        "| Case | Metric | Score | Threshold | Note |",
        "|---|---|---|---|---|",
    ]
    for row in failed[:limit]:
        note = row.get("error") or row.get("reason") or ""
        note = str(note).replace("|", "/").replace("\n", " ")[:220]
        lines.append(
            f"| {row['case_id']} | {_label(row['metric'])} | {_fmt(_as_float(row['score']))} | "
            f"{_fmt(_as_float(row['threshold']), 2)} | {note} |"
        )
    if len(failed) > limit:
        lines.append(f"| ... | {len(failed) - limit} more failing rows in results.csv | | | |")
    return lines


def write_summary(cases):
    rows = load_rows()
    traces = load_traces()
    answerable_ids = [case.id for case in cases if case.answerable]
    unanswerable_ids = [case.id for case in cases if not case.answerable]
    answerable_set = set(answerable_ids)
    unanswerable_set = set(unanswerable_ids)
    split_by_case = {case.id: case.split for case in cases}
    answerable_rows = [row for row in rows if row["case_id"] in answerable_set]
    abstention_rows = [row for row in rows if row["case_id"] in unanswerable_set]
    answerable_stats = _metric_stats(answerable_rows)
    abstention_stats = _metric_stats(abstention_rows)
    triad = _rag_triad(answerable_rows, answerable_ids)
    all_answerable_metrics = config.RETRIEVER_METRICS + config.GENERATOR_METRICS + config.SYSTEM_METRICS
    fully = _fully_passing(answerable_rows, answerable_ids, all_answerable_metrics)
    id_metrics = _id_retrieval(traces, answerable_ids)
    dev_count = sum(1 for case in cases if case.split == "dev")
    holdout_count = sum(1 for case in cases if case.split == "holdout")

    lines = [
        "# RAG Evaluation Report",
        "",
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- RAG generator: `{config.RAG_MODEL}` (temperature={config.RAG_TEMPERATURE}, top-k={config.RAG_TOP_K})",
        f"- Judge: `{config.JUDGE_MODEL}` (temperature={config.JUDGE_TEMPERATURE})",
        f"- Cases: {len(cases)} (answerable={len(answerable_ids)}, unanswerable={len(unanswerable_ids)}) | dev={dev_count}, holdout={holdout_count}",
        "",
        f"## {TIER_TITLES['retriever']}",
        "",
    ]
    lines.extend(_metric_table(config.RETRIEVER_METRICS, answerable_stats))
    lines.extend(["", f"## {TIER_TITLES['generator']}", ""])
    lines.extend(_metric_table(config.GENERATOR_METRICS, answerable_stats))
    lines.extend(["", f"## {TIER_TITLES['system']}", ""])
    triad_row = (
        f"| RAG Triad Pass Rate (composite) | n/a | n/a | {_pct(triad['pass_rate'])} | "
        f"{triad['passed']}/{triad['total']} | 0 | 1.00 |"
    )
    lines.extend(_metric_table(config.SYSTEM_METRICS, answerable_stats, extra_rows=[triad_row]))
    lines.extend(
        [
            "",
            f"- Fully passing cases (all 8 answerable metrics): {fully['passed']}/{fully['total']} ({_pct(fully['pass_rate'])})",
            "",
            "## ID-based Retrieval (top-k)",
            "",
            "| Metric | Value | Cases |",
            "|---|---|---|",
            f"| Hit@{config.RAG_TOP_K} | {_fmt(id_metrics['hit'])} | {id_metrics['n']} |",
            f"| Recall@{config.RAG_TOP_K} | {_fmt(id_metrics['recall'])} | {id_metrics['n']} |",
            f"| MRR@{config.RAG_TOP_K} | {_fmt(id_metrics['mrr'])} | {id_metrics['n']} |",
            "",
            "## Split Breakdown (mean / pass rate)",
            "",
        ]
    )
    lines.extend(_split_breakdown(answerable_rows, split_by_case, all_answerable_metrics))
    lines.extend(["", f"## {TIER_TITLES['abstention']}", ""])
    if unanswerable_ids:
        lines.extend(_metric_table(config.ABSTENTION_METRICS, abstention_stats))
    else:
        lines.append("No unanswerable cases selected.")
    lines.extend(["", "## Failures (sample)", ""])
    lines.extend(_failure_rows(answerable_rows + abstention_rows, limit=15))
    lines.append("")

    config.REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    for tier, keys in (
        ("retriever", config.RETRIEVER_METRICS),
        ("generator", config.GENERATOR_METRICS),
        ("system", config.SYSTEM_METRICS),
    ):
        for key in keys:
            entry = answerable_stats.get(key)
            if entry:
                print(f"[{tier}] {_label(key)}: mean={_fmt(entry['mean'])} pass={_pct(entry['pass_rate'])}")
    print(f"[system] RAG Triad pass rate: {_pct(triad['pass_rate'])} ({triad['passed']}/{triad['total']})")
    if unanswerable_ids:
        for key in config.ABSTENTION_METRICS:
            entry = abstention_stats.get(key)
            if entry:
                print(f"[abstention] {_label(key)}: mean={_fmt(entry['mean'])} pass={_pct(entry['pass_rate'])}")
    print(
        f"[retrieval-id] hit@{config.RAG_TOP_K}={_fmt(id_metrics['hit'])} recall@{config.RAG_TOP_K}={_fmt(id_metrics['recall'])} mrr={_fmt(id_metrics['mrr'])}"
    )
    return {
        "answerable": answerable_stats,
        "abstention": abstention_stats,
        "triad": triad,
        "fully_passing": fully,
        "id_retrieval": id_metrics,
    }
