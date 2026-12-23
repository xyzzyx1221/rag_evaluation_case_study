import json
from dataclasses import dataclass, field

from . import config


@dataclass
class EvalCase:
    id: str
    question: str
    ground_truth: str
    answerable: bool
    split: str
    source_type: str
    gold_chunk_ids: list[str] = field(default_factory=list)
    gold_context: str = ""
    evidence: list[str] = field(default_factory=list)


def load_manifest() -> dict:
    with open(config.CHUNK_MANIFEST_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def load_evidence() -> dict:
    with open(config.GOLDEN_EVIDENCE_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def load_cases() -> list[EvalCase]:
    with open(config.GOLDEN_SET_PATH, encoding="utf-8") as handle:
        raw = json.load(handle)
    manifest = load_manifest()
    evidence = load_evidence()
    cases = []
    for item in raw:
        ev = evidence.get(item["id"], {})
        if ev.get("type") == "multi":
            snippets = [ev.get("evidence_a", ""), ev.get("evidence_b", "")]
        else:
            snippets = [ev.get("evidence", "")]
        gold_ids = list(item.get("gold_chunk_ids", []))
        gold_context = "\n\n".join(manifest[cid]["text"] for cid in gold_ids if cid in manifest)
        cases.append(
            EvalCase(
                id=item["id"],
                question=item["question"],
                ground_truth=item["ground_truth"],
                answerable=bool(item.get("answerable")),
                split=item.get("split", "unknown"),
                source_type=item.get("source_type", "unknown"),
                gold_chunk_ids=gold_ids,
                gold_context=gold_context,
                evidence=[snippet for snippet in snippets if snippet],
            )
        )
    return cases
