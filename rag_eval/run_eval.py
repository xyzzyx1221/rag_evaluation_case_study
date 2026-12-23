import argparse
import csv
import json
import time

from . import config
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.test_case import LLMTestCase

from .dataset import load_cases
from .judge import GroqJudge
from .metrics import (
    build_abstention_metrics,
    build_generator_metrics,
    build_retriever_metrics,
    build_system_metrics,
    display_name_map,
)
from .rag_adapter import RagAdapter
from .summarize import write_summary

CSV_FIELDS = [
    "case_id",
    "split",
    "answerable",
    "tier",
    "metric",
    "score",
    "threshold",
    "success",
    "reason",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the DeepEval evaluation of the RAG system.")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N cases (0 means all).")
    parser.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    parser.add_argument("--fresh", action="store_true", help="Ignore cached traces and metric results.")
    parser.add_argument("--reuse-index", action="store_true", help="Reuse the existing Chroma index.")
    parser.add_argument(
        "--skip-metrics",
        default="",
        help="Comma-separated metric keys to skip, e.g. contextual_relevancy.",
    )
    parser.add_argument(
        "--groups",
        default="retriever,generator,system,abstention",
        help="Comma-separated tiers to run: retriever,generator,system,abstention.",
    )
    return parser.parse_args()


def filter_metrics(metrics, skip):
    wanted = {item.strip() for item in skip.split(",") if item.strip()}
    return {key: metric for key, metric in metrics.items() if key not in wanted}


def validate_paths():
    required = [
        config.DOCUMENT_DIR,
        config.GOLDEN_SET_PATH,
        config.GOLDEN_EVIDENCE_PATH,
        config.CHUNK_MANIFEST_PATH,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs: " + ", ".join(missing))
    if not config.RAG_API_KEY:
        raise ValueError("RAG_API_KEY is missing. Add it to the .env file.")
    if not config.JUDGE_API_KEY:
        raise ValueError("JUDGE_API_KEY is missing. Add it to the .env file.")


def load_jsonl(path):
    records = {}
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    records[record["case_id"]] = record
    return records


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_done_metrics(path):
    latest = {}
    if path.exists():
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                latest[(row["case_id"], row["metric"])] = row
    done = set()
    for key, row in latest.items():
        scored = str(row.get("score", "")).strip() != "" and str(row.get("success", "")).strip() != ""
        if not row.get("error") and scored:
            done.add(key)
    return done


def append_csv(path, rows):
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def select_cases(args):
    cases = load_cases()
    if args.split != "all":
        cases = [case for case in cases if case.split == args.split]
    if args.limit > 0:
        answerable = [case for case in cases if case.answerable]
        unanswerable = [case for case in cases if not case.answerable]
        picked = []
        while len(picked) < args.limit and (answerable or unanswerable):
            if answerable:
                picked.append(answerable.pop(0))
            if len(picked) < args.limit and unanswerable:
                picked.append(unanswerable.pop(0))
        cases = picked
    return cases


def collect_traces(adapter, cases, fresh):
    existing = load_jsonl(config.TRACES_PATH)
    traces = {}
    for case in cases:
        if not fresh and case.id in existing:
            traces[case.id] = existing[case.id]
            continue
        started = time.perf_counter()
        result = adapter.answer_and_context(case.question)
        record = {
            "case_id": case.id,
            "split": case.split,
            "answerable": case.answerable,
            "question": case.question,
            "actual_output": result["actual_output"],
            "retrieval_context": result["retrieval_context"],
            "retrieved_ids": result["retrieved_ids"],
            "gold_chunk_ids": case.gold_chunk_ids,
            "latency_sec": round(time.perf_counter() - started, 3),
        }
        append_jsonl(config.TRACES_PATH, record)
        traces[case.id] = record
        print(f"[trace {len(traces)}/{len(cases)}] {case.id} answerable={case.answerable} ids={result['retrieved_ids']}")
    return traces


def to_test_case(case, trace):
    return LLMTestCase(
        input=case.question,
        actual_output=trace["actual_output"],
        expected_output=case.ground_truth,
        retrieval_context=trace["retrieval_context"],
        context=trace["retrieval_context"],
    )


def run_group(group_name, cases, traces, metrics, done, name_map):
    for key, metric in metrics.items():
        pending = [case for case in cases if (case.id, key) not in done]
        if not pending:
            print(f"[{group_name}] {key}: all rows present, skipping")
            continue
        test_cases = [to_test_case(case, traces[case.id]) for case in pending]
        print(f"[{group_name}] {key}: evaluating {len(pending)} cases")
        result = evaluate(
            test_cases=test_cases,
            metrics=[metric],
            async_config=AsyncConfig(run_async=False),
            display_config=DisplayConfig(show_indicator=True, print_results=False, inspect_after_run=False),
            error_config=ErrorConfig(ignore_errors=True),
            cache_config=CacheConfig(write_cache=False, use_cache=False),
        )
        rows = []
        for case, test_result in zip(pending, result.test_results):
            data = None
            for metric_data in test_result.metrics_data or []:
                mapped = name_map.get(metric_data.name) or name_map.get(
                    str(metric_data.name).replace(" [GEval]", "")
                )
                if mapped == key:
                    data = metric_data
                    break
            row = {
                "case_id": case.id,
                "split": case.split,
                "answerable": case.answerable,
                "tier": "abstention" if not case.answerable else config.METRIC_TIERS[key],
                "metric": key,
                "score": "",
                "threshold": metric.threshold,
                "success": "",
                "reason": "",
                "error": "",
            }
            if data is None:
                row["error"] = "metric result missing"
            elif data.error is not None:
                row["error"] = str(data.error).replace("\n", " ")
            else:
                if data.score is not None:
                    row["score"] = round(float(data.score), 6)
                if data.threshold is not None:
                    row["threshold"] = data.threshold
                if data.success is not None:
                    row["success"] = data.success
                if data.reason is not None:
                    row["reason"] = str(data.reason).replace("\n", " ")
            rows.append(row)
        append_csv(config.RESULTS_CSV, rows)
        for row in rows:
            if not row["error"]:
                done.add((row["case_id"], row["metric"]))
        failed = sum(1 for row in rows if row["error"])
        print(f"[{group_name}] {key}: wrote {len(rows)} rows, errors={failed}")


def main() -> int:
    args = parse_args()
    validate_paths()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        for path in (config.TRACES_PATH, config.RESULTS_CSV):
            if path.exists():
                path.unlink()
    cases = select_cases(args)
    if not cases:
        raise RuntimeError("No cases selected for evaluation.")
    answerable_count = sum(1 for case in cases if case.answerable)
    print(f"Selected {len(cases)} cases | answerable={answerable_count} | unanswerable={len(cases) - answerable_count}")
    adapter = RagAdapter()
    index_size = adapter.load_or_build_index(rebuild=not args.reuse_index)
    print(f"Chroma index size: {index_size}")
    if index_size == 0:
        raise RuntimeError("Chroma index is empty. Re-run without --reuse-index.")
    traces = collect_traces(adapter, cases, args.fresh)
    judge = GroqJudge()
    name_map = display_name_map()
    done = load_done_metrics(config.RESULTS_CSV)
    answerable_cases = [case for case in cases if case.answerable]
    unanswerable_cases = [case for case in cases if not case.answerable]
    groups = {item.strip() for item in args.groups.split(",") if item.strip()}
    if answerable_cases:
        if "retriever" in groups:
            run_group(
                "retriever",
                answerable_cases,
                traces,
                filter_metrics(build_retriever_metrics(judge), args.skip_metrics),
                done,
                name_map,
            )
        if "generator" in groups:
            run_group(
                "generator",
                answerable_cases,
                traces,
                filter_metrics(build_generator_metrics(judge), args.skip_metrics),
                done,
                name_map,
            )
        if "system" in groups:
            run_group(
                "system",
                answerable_cases,
                traces,
                filter_metrics(build_system_metrics(judge), args.skip_metrics),
                done,
                name_map,
            )
    if "abstention" in groups and unanswerable_cases:
        run_group(
            "abstention",
            unanswerable_cases,
            traces,
            filter_metrics(build_abstention_metrics(judge), args.skip_metrics),
            done,
            name_map,
        )
    write_summary(cases)
    print(f"Report written to {config.REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
