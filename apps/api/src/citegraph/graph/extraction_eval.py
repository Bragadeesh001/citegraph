import argparse
import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast

from citegraph.config import REPO_ROOT, Settings, get_settings
from citegraph.embeddings.fastembed_provider import (
    EmbeddingProvider,
    FakeEmbeddingProvider,
    FastEmbedProvider,
)
from citegraph.gateway.fake import FakeGeminiGateway
from citegraph.gateway.gemini import GeminiGateway
from citegraph.gateway.types import LLMGateway, ModelTier, resolve_model_for_tier
from citegraph.graph.extractor import (
    ALL_EXTRACTION_STRATEGIES,
    DEFAULT_DEMOS_PATH,
    VALID_ENTITY_TYPES,
    VALID_RELATION_TYPES,
    ExtractionDemo,
    ExtractionPromptStrategy,
    LLMSemanticExtractor,
    load_extraction_demos,
    normalize_entity_name,
    resolve_entities,
)

DEFAULT_BENCHMARK_PATH = REPO_ROOT / "evals" / "extraction_benchmark.jsonl"
DEFAULT_REPORT_PATH = REPO_ROOT / "evals" / "extraction_eval_report.json"

_WORD_RE = re.compile(r"[a-z0-9]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_PARETO_QUALITY_MARGIN = 0.03


@dataclass(frozen=True, slots=True)
class GoldEntity:
    name: str
    entity_type: str


@dataclass(frozen=True, slots=True)
class GoldRelation:
    source: str
    target: str
    relation_type: str


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    domain: str
    text: str
    entities: list[GoldEntity]
    relations: list[GoldRelation]


@dataclass(frozen=True, slots=True)
class CaseScore:
    case_id: str
    domain: str
    entity_exact_tp: int
    entity_soft_tp: int
    entity_pred_count: int
    entity_gold_count: int
    entity_type_correct: int
    relation_pair_tp: int
    relation_triple_tp: int
    relation_pred_count: int
    relation_gold_count: int
    ontology_valid_items: int
    ontology_total_items: int
    calls: int
    invalid_json_calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: int


@dataclass(frozen=True, slots=True)
class StrategySummary:
    strategy: ExtractionPromptStrategy
    cases: int
    entity_exact_precision: float
    entity_exact_recall: float
    entity_exact_f1: float
    entity_soft_precision: float
    entity_soft_recall: float
    entity_soft_f1: float
    entity_type_accuracy: float
    relation_pair_precision: float
    relation_pair_recall: float
    relation_pair_f1: float
    relation_triple_precision: float
    relation_triple_recall: float
    relation_triple_f1: float
    composite_score: float
    ontology_compliance: float
    json_validity: float
    avg_calls_per_case: float
    mean_latency_ms: float
    total_tokens_in: int
    total_tokens_out: int
    total_cost_usd: float
    cost_per_1k_chunks_usd: float
    per_domain_composite: dict[str, float]


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    provider: str
    model: str
    embedding_provider: str
    dataset_path: str
    demos_path: str
    num_cases: int
    strategies: list[StrategySummary]
    quality_winner: str
    production_winner: str
    winner_rationale: str


def load_benchmark_cases(path: Path | None = None) -> list[BenchmarkCase]:
    target = path or DEFAULT_BENCHMARK_PATH
    cases: list[BenchmarkCase] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        cases.append(
            BenchmarkCase(
                case_id=str(raw["id"]),
                domain=str(raw.get("domain", "general")),
                text=str(raw["text"]),
                entities=[
                    GoldEntity(name=str(e["name"]), entity_type=str(e["entity_type"]))
                    for e in raw.get("entities", [])
                ],
                relations=[
                    GoldRelation(
                        source=str(r["source"]),
                        target=str(r["target"]),
                        relation_type=str(r["relation_type"]),
                    )
                    for r in raw.get("relations", [])
                ],
            )
        )
    return cases


def _prf(tp: int, pred_total: int, gold_total: int) -> tuple[float, float, float]:
    precision = tp / pred_total if pred_total > 0 else 0.0
    recall = tp / gold_total if gold_total > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def _alnum_key(name: str) -> str:
    return "".join(ch for ch in normalize_entity_name(name) if ch.isalnum())


def _entity_similarity(pred_name: str, gold_name: str) -> tuple[float, bool]:
    """Return (similarity_score, is_exact_canonical_match)."""
    p_key = _alnum_key(pred_name)
    g_key = _alnum_key(gold_name)
    if p_key and p_key == g_key:
        return 1.0, True

    p_nums = _NUM_RE.findall(pred_name.lower())
    g_nums = _NUM_RE.findall(gold_name.lower())
    if p_nums and g_nums and p_nums != g_nums:
        return 0.0, False

    p_tokens = set(_WORD_RE.findall(normalize_entity_name(pred_name)))
    g_tokens = set(_WORD_RE.findall(normalize_entity_name(gold_name)))
    if not p_tokens or not g_tokens:
        return 0.0, False

    inter = p_tokens.intersection(g_tokens)
    if not inter:
        return 0.0, False

    jaccard = len(inter) / len(p_tokens.union(g_tokens))
    containment = len(inter) / min(len(p_tokens), len(g_tokens))
    if containment >= 0.65 and jaccard >= 0.45:
        return round(0.5 * jaccard + 0.5 * containment, 4), False
    return 0.0, False


def _align_entities(
    pred_names: Sequence[str],
    gold_names: Sequence[str],
) -> tuple[dict[int, int], int]:
    """Greedy 1-to-1 bipartite matching between predicted and gold entities.

    Returns (pred_idx -> gold_idx alignment map, exact_match_count).
    """
    candidates: list[tuple[float, bool, int, int]] = []
    for p_idx, p_name in enumerate(pred_names):
        for g_idx, g_name in enumerate(gold_names):
            score, exact = _entity_similarity(p_name, g_name)
            if score > 0.0:
                candidates.append((score, exact, p_idx, g_idx))

    candidates.sort(key=lambda item: (item[1], item[0]), reverse=True)
    matched_preds: set[int] = set()
    matched_golds: set[int] = set()
    alignment: dict[int, int] = {}
    exact_count = 0

    for _, exact, p_idx, g_idx in candidates:
        if p_idx in matched_preds or g_idx in matched_golds:
            continue
        matched_preds.add(p_idx)
        matched_golds.add(g_idx)
        alignment[p_idx] = g_idx
        if exact:
            exact_count += 1

    return alignment, exact_count


def _score_case(
    case: BenchmarkCase,
    *,
    pred_entities: Sequence[tuple[str, str, str]],
    pred_relations: Sequence[tuple[str, str, str]],
    calls: int,
    invalid_json_calls: int,
    tokens_in: int,
    tokens_out: int,
    cost_usd: Decimal,
    latency_ms: int,
) -> CaseScore:
    pred_names = [name for name, _, _ in pred_entities]
    gold_names = [g.name for g in case.entities]
    alignment, exact_tp = _align_entities(pred_names, gold_names)
    soft_tp = len(alignment)

    type_correct = 0
    for p_idx, g_idx in alignment.items():
        if pred_entities[p_idx][1] == case.entities[g_idx].entity_type:
            type_correct += 1

    # Map normalized predicted entity name -> matched gold entity index for relation scoring
    norm_to_gold_idx: dict[str, int] = {}
    for p_idx, g_idx in alignment.items():
        norm_to_gold_idx[pred_entities[p_idx][2]] = g_idx

    gold_key_to_idx = {_alnum_key(g.name): idx for idx, g in enumerate(case.entities)}

    def _resolve_gold_idx(norm_name: str) -> int | None:
        if norm_name in norm_to_gold_idx:
            return norm_to_gold_idx[norm_name]
        best_idx: int | None = None
        best_score = 0.0
        for idx, gold_ent in enumerate(case.entities):
            score, _ = _entity_similarity(norm_name, gold_ent.name)
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    gold_pairs: list[tuple[int, int]] = []
    gold_triples: list[tuple[int, int, str]] = []
    for grel in case.relations:
        s_idx = gold_key_to_idx.get(_alnum_key(grel.source))
        t_idx = gold_key_to_idx.get(_alnum_key(grel.target))
        if s_idx is not None and t_idx is not None:
            gold_pairs.append((s_idx, t_idx))
            gold_triples.append((s_idx, t_idx, grel.relation_type))

    remaining_pairs = list(gold_pairs)
    remaining_triples = list(gold_triples)
    pair_tp = 0
    triple_tp = 0

    for src_norm, dst_norm, rtype in pred_relations:
        s_idx = _resolve_gold_idx(src_norm)
        t_idx = _resolve_gold_idx(dst_norm)
        if s_idx is None or t_idx is None:
            continue
        pair = (s_idx, t_idx)
        if pair in remaining_pairs:
            remaining_pairs.remove(pair)
            pair_tp += 1
        triple = (s_idx, t_idx, rtype)
        if triple in remaining_triples:
            remaining_triples.remove(triple)
            triple_tp += 1

    valid_ent = sum(1 for _, etype, _ in pred_entities if etype in VALID_ENTITY_TYPES)
    valid_rel = sum(1 for _, _, rtype in pred_relations if rtype in VALID_RELATION_TYPES)

    return CaseScore(
        case_id=case.case_id,
        domain=case.domain,
        entity_exact_tp=exact_tp,
        entity_soft_tp=soft_tp,
        entity_pred_count=len(pred_entities),
        entity_gold_count=len(case.entities),
        entity_type_correct=type_correct,
        relation_pair_tp=pair_tp,
        relation_triple_tp=triple_tp,
        relation_pred_count=len(pred_relations),
        relation_gold_count=len(gold_triples),
        ontology_valid_items=valid_ent + valid_rel,
        ontology_total_items=len(pred_entities) + len(pred_relations),
        calls=calls,
        invalid_json_calls=invalid_json_calls,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=float(cost_usd),
        latency_ms=latency_ms,
    )


def _compute_composite(
    *,
    entity_soft_f1: float,
    entity_type_accuracy: float,
    relation_pair_f1: float,
    relation_triple_f1: float,
) -> float:
    return round(
        0.45 * entity_soft_f1
        + 0.15 * entity_type_accuracy
        + 0.15 * relation_pair_f1
        + 0.25 * relation_triple_f1,
        4,
    )


def _aggregate_strategy(
    strategy: ExtractionPromptStrategy,
    scores: Sequence[CaseScore],
) -> StrategySummary:
    n = len(scores)
    e_exact_tp = sum(s.entity_exact_tp for s in scores)
    e_soft_tp = sum(s.entity_soft_tp for s in scores)
    e_pred = sum(s.entity_pred_count for s in scores)
    e_gold = sum(s.entity_gold_count for s in scores)
    e_type_ok = sum(s.entity_type_correct for s in scores)

    r_pair_tp = sum(s.relation_pair_tp for s in scores)
    r_triple_tp = sum(s.relation_triple_tp for s in scores)
    r_pred = sum(s.relation_pred_count for s in scores)
    r_gold = sum(s.relation_gold_count for s in scores)

    ont_valid = sum(s.ontology_valid_items for s in scores)
    ont_total = sum(s.ontology_total_items for s in scores)
    total_calls = sum(s.calls for s in scores)
    total_invalid = sum(s.invalid_json_calls for s in scores)
    total_in = sum(s.tokens_in for s in scores)
    total_out = sum(s.tokens_out for s in scores)
    total_cost = sum(s.cost_usd for s in scores)
    mean_latency = sum(s.latency_ms for s in scores) / max(1, n)

    ee_p, ee_r, ee_f1 = _prf(e_exact_tp, e_pred, e_gold)
    es_p, es_r, es_f1 = _prf(e_soft_tp, e_pred, e_gold)
    type_acc = round(e_type_ok / e_soft_tp, 4) if e_soft_tp > 0 else 0.0
    rp_p, rp_r, rp_f1 = _prf(r_pair_tp, r_pred, r_gold)
    rt_p, rt_r, rt_f1 = _prf(r_triple_tp, r_pred, r_gold)

    composite = _compute_composite(
        entity_soft_f1=es_f1,
        entity_type_accuracy=type_acc,
        relation_pair_f1=rp_f1,
        relation_triple_f1=rt_f1,
    )

    domains = sorted({s.domain for s in scores})
    per_domain_composite: dict[str, float] = {}
    for dom in domains:
        dom_scores = [s for s in scores if s.domain == dom]
        _, _, d_es_f1 = _prf(
            sum(s.entity_soft_tp for s in dom_scores),
            sum(s.entity_pred_count for s in dom_scores),
            sum(s.entity_gold_count for s in dom_scores),
        )
        d_soft_tp = sum(s.entity_soft_tp for s in dom_scores)
        d_type_acc = sum(s.entity_type_correct for s in dom_scores) / d_soft_tp if d_soft_tp else 0
        _, _, d_rp_f1 = _prf(
            sum(s.relation_pair_tp for s in dom_scores),
            sum(s.relation_pred_count for s in dom_scores),
            sum(s.relation_gold_count for s in dom_scores),
        )
        _, _, d_rt_f1 = _prf(
            sum(s.relation_triple_tp for s in dom_scores),
            sum(s.relation_pred_count for s in dom_scores),
            sum(s.relation_gold_count for s in dom_scores),
        )
        per_domain_composite[dom] = _compute_composite(
            entity_soft_f1=d_es_f1,
            entity_type_accuracy=d_type_acc,
            relation_pair_f1=d_rp_f1,
            relation_triple_f1=d_rt_f1,
        )

    return StrategySummary(
        strategy=strategy,
        cases=n,
        entity_exact_precision=ee_p,
        entity_exact_recall=ee_r,
        entity_exact_f1=ee_f1,
        entity_soft_precision=es_p,
        entity_soft_recall=es_r,
        entity_soft_f1=es_f1,
        entity_type_accuracy=type_acc,
        relation_pair_precision=rp_p,
        relation_pair_recall=rp_r,
        relation_pair_f1=rp_f1,
        relation_triple_precision=rt_p,
        relation_triple_recall=rt_r,
        relation_triple_f1=rt_f1,
        composite_score=composite,
        ontology_compliance=round(ont_valid / ont_total, 4) if ont_total > 0 else 0.0,
        json_validity=round((total_calls - total_invalid) / total_calls, 4)
        if total_calls > 0
        else 0.0,
        avg_calls_per_case=round(total_calls / max(1, n), 2),
        mean_latency_ms=round(mean_latency, 1),
        total_tokens_in=total_in,
        total_tokens_out=total_out,
        total_cost_usd=round(total_cost, 6),
        cost_per_1k_chunks_usd=round((total_cost / max(1, n)) * 1000.0, 4),
        per_domain_composite=per_domain_composite,
    )


def _select_winners(summaries: Sequence[StrategySummary]) -> tuple[str, str, str]:
    if not summaries:
        return "none", "none", "No strategies evaluated."
    quality_winner = max(
        summaries,
        key=lambda s: (s.composite_score, s.relation_triple_f1, s.entity_soft_f1),
    )
    near_best = [
        s
        for s in summaries
        if (quality_winner.composite_score - s.composite_score) <= _PARETO_QUALITY_MARGIN
    ]
    production_winner = min(
        near_best,
        key=lambda s: (s.cost_per_1k_chunks_usd, s.mean_latency_ms, -s.composite_score),
    )
    if production_winner.strategy == quality_winner.strategy:
        rationale = (
            f"'{production_winner.strategy}' wins both overall quality "
            f"(composite={production_winner.composite_score:.4f}, "
            f"entity_soft_f1={production_winner.entity_soft_f1:.4f}, "
            f"rel_triple_f1={production_winner.relation_triple_f1:.4f}) "
            f"and production Pareto efficiency "
            f"(${production_winner.cost_per_1k_chunks_usd:.4f}/1k chunks, "
            f"{production_winner.mean_latency_ms:.0f} ms/chunk)."
        )
    else:
        rationale = (
            f"Quality leader is '{quality_winner.strategy}' "
            f"(composite={quality_winner.composite_score:.4f}, "
            f"${quality_winner.cost_per_1k_chunks_usd:.4f}/1k chunks), while production Pareto "
            f"winner within {_PARETO_QUALITY_MARGIN:.2f} composite margin is "
            f"'{production_winner.strategy}' (composite={production_winner.composite_score:.4f}, "
            f"${production_winner.cost_per_1k_chunks_usd:.4f}/1k chunks, "
            f"{production_winner.mean_latency_ms:.0f} ms/chunk)."
        )
    return quality_winner.strategy, production_winner.strategy, rationale


async def run_extraction_benchmark(
    *,
    gateway: LLMGateway,
    embeddings: EmbeddingProvider,
    cases: Sequence[BenchmarkCase],
    demos: Sequence[ExtractionDemo],
    strategies: Sequence[ExtractionPromptStrategy] = ALL_EXTRACTION_STRATEGIES,
    provider_label: str = "fake",
    model_label: str = "fake",
    embedding_label: str = "fake",
    dataset_path: str = str(DEFAULT_BENCHMARK_PATH),
    demos_path: str = str(DEFAULT_DEMOS_PATH),
    concurrency: int = 2,
) -> BenchmarkReport:
    sem = asyncio.Semaphore(max(1, concurrency))
    summaries: list[StrategySummary] = []

    for strategy in strategies:
        extractor = LLMSemanticExtractor(
            gateway=gateway,
            strategy=strategy,
            embeddings=embeddings,
            demos=demos,
        )

        async def _eval_one(
            case: BenchmarkCase,
            active_extractor: LLMSemanticExtractor = extractor,
        ) -> CaseScore:
            async with sem:
                extracted = await active_extractor.extract(case.text)
                resolved_entities, resolved_relations = await resolve_entities(
                    extracted.entities,
                    extracted.relations,
                    embeddings=embeddings,
                )
                return _score_case(
                    case,
                    pred_entities=[
                        (e.name, e.entity_type, e.normalized_name) for e in resolved_entities
                    ],
                    pred_relations=[
                        (r.source_normalized, r.target_normalized, r.relation_type)
                        for r in resolved_relations
                    ],
                    calls=extracted.usage.calls,
                    invalid_json_calls=extracted.usage.invalid_json_calls,
                    tokens_in=extracted.usage.tokens_in,
                    tokens_out=extracted.usage.tokens_out,
                    cost_usd=extracted.usage.cost_usd,
                    latency_ms=extracted.usage.latency_ms,
                )

        case_scores = await asyncio.gather(*(_eval_one(case) for case in cases))
        summaries.append(_aggregate_strategy(strategy, case_scores))

    quality_winner, production_winner, rationale = _select_winners(summaries)
    return BenchmarkReport(
        provider=provider_label,
        model=model_label,
        embedding_provider=embedding_label,
        dataset_path=dataset_path,
        demos_path=demos_path,
        num_cases=len(cases),
        strategies=summaries,
        quality_winner=quality_winner,
        production_winner=production_winner,
        winner_rationale=rationale,
    )


def format_scorecard_table(report: BenchmarkReport) -> str:
    header = (
        f"CiteGraph Graph Extraction Benchmark ({report.num_cases} multi-domain cases | "
        f"provider={report.provider} | model={report.model} | "
        f"embeddings={report.embedding_provider})"
    )
    cols = (
        f"{'Strategy':<17} {'Comp':>6} {'EntSoftF1':>9} {'EntExF1':>7} {'TypeAcc':>7} "
        f"{'RelPair':>7} {'RelTrip':>7} {'Schema':>6} {'JSON':>5} {'Calls':>5} "
        f"{'LatMs':>7} {'$/1k':>7}"
    )
    sep = "-" * len(cols)
    rows = [header, sep, cols, sep]
    for s in sorted(report.strategies, key=lambda x: x.composite_score, reverse=True):
        rows.append(
            f"{s.strategy:<17} {s.composite_score:>6.3f} {s.entity_soft_f1:>9.3f} "
            f"{s.entity_exact_f1:>7.3f} {s.entity_type_accuracy:>7.3f} "
            f"{s.relation_pair_f1:>7.3f} {s.relation_triple_f1:>7.3f} "
            f"{s.ontology_compliance:>6.3f} {s.json_validity:>5.2f} {s.avg_calls_per_case:>5.1f} "
            f"{s.mean_latency_ms:>7.0f} {s.cost_per_1k_chunks_usd:>7.4f}"
        )
    rows.extend(
        [
            sep,
            f"Quality Winner    : {report.quality_winner}",
            f"Production Winner : {report.production_winner}",
            f"Rationale         : {report.winner_rationale}",
        ]
    )
    return "\n".join(rows)


def _build_runtime_settings(
    *,
    provider: Literal["fake", "gemini"],
    model_override: str | None,
) -> Settings:
    get_settings.cache_clear()
    base = get_settings()
    updates: dict[str, Any] = {"llm_provider": provider}
    if model_override:
        updates["gemini_fast_model"] = model_override
    return base.model_copy(update=updates)


def _parse_strategies(raw: str) -> list[ExtractionPromptStrategy]:
    requested = [item.strip() for item in raw.split(",") if item.strip()]
    valid_set = set(ALL_EXTRACTION_STRATEGIES)
    invalid = [s for s in requested if s not in valid_set]
    if invalid:
        raise ValueError(
            f"Unknown strategies {invalid}; expected subset of {list(ALL_EXTRACTION_STRATEGIES)}"
        )
    return [cast(ExtractionPromptStrategy, s) for s in requested]


async def _async_main(args: argparse.Namespace) -> int:
    provider: Literal["fake", "gemini"] = args.provider
    settings = _build_runtime_settings(provider=provider, model_override=args.model)
    gateway: LLMGateway = (
        GeminiGateway(settings=settings, timeout_seconds=45.0, max_retries=3)
        if provider == "gemini"
        else FakeGeminiGateway(settings=settings)
    )
    embed_choice: Literal["fake", "fastembed"] = args.embedding_provider
    embeddings: EmbeddingProvider = (
        FastEmbedProvider(settings=settings)
        if embed_choice == "fastembed"
        else FakeEmbeddingProvider(settings=settings)
    )

    dataset_path = Path(args.dataset)
    demos_path = Path(args.demos)
    cases = load_benchmark_cases(dataset_path)
    demos = load_extraction_demos(demos_path)
    strategies = _parse_strategies(args.strategies)

    model_name = (
        resolve_model_for_tier(ModelTier.FAST, settings) if provider == "gemini" else "fake-fast"
    )
    report = await run_extraction_benchmark(
        gateway=gateway,
        embeddings=embeddings,
        cases=cases,
        demos=demos,
        strategies=strategies,
        provider_label=provider,
        model_label=model_name,
        embedding_label=embed_choice,
        dataset_path=str(dataset_path),
        demos_path=str(demos_path),
        concurrency=args.concurrency,
    )

    print(format_scorecard_table(report))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved full JSON report to {out_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark 5 LLM prompting strategies for CiteGraph knowledge-graph extraction."
    )
    parser.add_argument(
        "--provider",
        choices=("fake", "gemini"),
        default="fake",
        help="LLM gateway provider ('gemini' for live benchmark, 'fake' for offline CI smoke).",
    )
    parser.add_argument(
        "--embedding-provider",
        choices=("fake", "fastembed"),
        default="fake",
        help="Embedding backend for dynamic_rag demo retrieval and entity resolution.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional override for GEMINI_FAST_MODEL during live Gemini runs.",
    )
    parser.add_argument(
        "--strategies",
        default=",".join(ALL_EXTRACTION_STRATEGIES),
        help="Comma-separated list of strategies to evaluate.",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_BENCHMARK_PATH),
        help="Path to benchmark JSONL dataset.",
    )
    parser.add_argument(
        "--demos",
        default=str(DEFAULT_DEMOS_PATH),
        help="Path to disjoint dynamic_rag demonstration bank JSONL.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_REPORT_PATH),
        help="Path to write JSON evaluation report.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Max concurrent benchmark cases per strategy.",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
