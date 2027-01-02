import json
import uuid
from decimal import Decimal
from pathlib import Path

import pytest
from qdrant_client import models

from citegraph.auth.dependencies import AuthContext
from citegraph.config import get_settings
from citegraph.embeddings.fastembed_provider import EmbeddingProvider, FakeEmbeddingProvider
from citegraph.gateway.fake import FakeGeminiGateway
from citegraph.gateway.types import CompletionRequest, CompletionResponse
from citegraph.graph.extraction_eval import (
    format_scorecard_table,
    load_benchmark_cases,
    run_extraction_benchmark,
)
from citegraph.graph.extractor import (
    ALL_EXTRACTION_STRATEGIES,
    DEFAULT_ONTOLOGY,
    ClauseGraphExtraction,
    ExtractedEntity,
    ExtractedRelation,
    ExtractionUsage,
    LLMSemanticExtractor,
    OntologySchema,
    discover_schema,
    extract_clause_graph,
    extract_python_ast_graph,
    extract_query_entities,
    load_extraction_demos,
    normalize_entity_name,
    resolve_entities,
    select_diverse_sample,
)
from citegraph.graph.neo4j_store import (
    Neo4jClauseGraphInput,
    Neo4jClauseNode,
    Neo4jDocumentNode,
    Neo4jStore,
)
from citegraph.ingestion.chunkers import compute_chunk_hash
from citegraph.retrieval.qdrant_store import QdrantChunkRecord, QdrantStore, SparseMode


def _make_auth(tenant_id: str, *roles: str) -> AuthContext:
    return AuthContext(
        actor_id=f"user:{uuid.uuid4().hex[:8]}",
        tenant_id=tenant_id,
        roles=tuple(roles),
        scopes=(),
        auth_type="session",
    )


async def _build_record(
    embedder: EmbeddingProvider,
    *,
    tenant_id: str,
    doc_id: str,
    version_id: str,
    allowed_roles: list[str],
    text: str,
    doc_type: str = "policy_pdf",
    effective_date: str = "2026-01-01",
    is_active: bool = True,
    clause_id: str | None = None,
) -> QdrantChunkRecord:
    dense = (await embedder.embed_dense([text]))[0]
    bm25 = (await embedder.embed_bm25([text]))[0]
    splade = (await embedder.embed_splade([text]))[0]
    colbert = (await embedder.embed_colbert([text]))[0]
    return QdrantChunkRecord(
        chunk_id=str(uuid.uuid4()),
        document_id=doc_id,
        document_version_id=version_id,
        parent_chunk_id=None,
        tenant_id=tenant_id,
        allowed_roles=allowed_roles,
        doc_type=doc_type,
        effective_date=effective_date,
        is_active=is_active,
        chunk_index=0,
        text=text,
        char_start=0,
        char_end=len(text),
        page_number=1,
        section_path="Section 4: Cataract",
        clause_id=clause_id,
        chunk_hash=compute_chunk_hash(text),
        context_prefix=None,
        dense_vector=dense,
        bm25_vector=bm25,
        splade_vector=splade,
        colbert_vectors=colbert,
    )


async def test_qdrant_dynamic_collection_contract_and_payload_indexes() -> None:
    get_settings.cache_clear()
    settings = get_settings()
    default_embedder = FakeEmbeddingProvider(settings=settings)
    store = QdrantStore(settings=settings)
    custom_collection = f"citegraph_contract_test_{uuid.uuid4().hex[:8]}"
    custom_store = QdrantStore(collection_name=custom_collection, settings=settings)

    try:
        assert await store.ready() is True
        await store.ensure_collection(default_embedder)

        info = await store.client.get_collection(store.collection_name)
        vectors = info.config.params.vectors
        assert isinstance(vectors, dict)
        assert vectors["dense"].size == default_embedder.dense_dimension
        assert vectors["dense"].distance == models.Distance.COSINE
        assert vectors["colbert"].size == default_embedder.colbert_dimension
        assert vectors["colbert"].multivector_config is not None
        assert (
            vectors["colbert"].multivector_config.comparator == models.MultiVectorComparator.MAX_SIM
        )

        sparse_cfg = info.config.params.sparse_vectors
        assert sparse_cfg is not None
        assert "bm25" in sparse_cfg
        assert sparse_cfg["bm25"].modifier == models.Modifier.IDF
        assert "splade" in sparse_cfg

        schema = info.payload_schema
        for indexed_field in ("tenant_id", "allowed_roles", "doc_type", "is_active"):
            assert indexed_field in schema

        # Verify ensure_collection reads non-default dimensions and distance dynamically
        custom_embedder = FakeEmbeddingProvider(
            settings=settings,
            dense_dimension=256,
            dense_distance="dot",
            colbert_dimension=64,
        )
        await custom_store.ensure_collection(custom_embedder)
        custom_info = await custom_store.client.get_collection(custom_collection)
        custom_vecs = custom_info.config.params.vectors
        assert isinstance(custom_vecs, dict)
        assert custom_vecs["dense"].size == 256
        assert custom_vecs["dense"].distance == models.Distance.DOT
        assert custom_vecs["colbert"].size == 64

        with pytest.raises(ValueError, match="dense dimension mismatch"):
            await custom_store.ensure_collection(default_embedder)
    finally:
        if await custom_store.client.collection_exists(custom_collection):
            await custom_store.client.delete_collection(custom_collection)
        await custom_store.close()
        await store.close()


async def test_qdrant_hybrid_search_bm25_splade_colbert_and_acl_isolation() -> None:
    get_settings.cache_clear()
    settings = get_settings()
    embedder = FakeEmbeddingProvider(settings=settings)
    store = QdrantStore(settings=settings)

    tenant_a = f"tenant_q_a_{uuid.uuid4().hex[:8]}"
    tenant_b = f"tenant_q_b_{uuid.uuid4().hex[:8]}"
    doc_a = str(uuid.uuid4())
    doc_restricted = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    ver_a = str(uuid.uuid4())
    ver_old = str(uuid.uuid4())
    ver_restricted = str(uuid.uuid4())
    ver_b = str(uuid.uuid4())

    try:
        await store.ensure_collection(embedder)

        cataract_rec = await _build_record(
            embedder,
            tenant_id=tenant_a,
            doc_id=doc_a,
            version_id=ver_a,
            allowed_roles=["admin", "analyst"],
            text=(
                "Clause 4.2 Cataract surgery waiting period is 24 months with sub-limit "
                "INR 40,000 per eye under Star Health Policy 2026."
            ),
            effective_date="2026-01-01",
            is_active=True,
            clause_id="4.2",
        )
        old_cataract_rec = await _build_record(
            embedder,
            tenant_id=tenant_a,
            doc_id=doc_a,
            version_id=ver_old,
            allowed_roles=["admin", "analyst"],
            text=(
                "Clause 4.2 Historical 2024 cataract surgery waiting period was 36 months "
                "with sub-limit INR 25,000 per eye."
            ),
            effective_date="2024-01-01",
            is_active=False,
            clause_id="4.2",
        )
        k8s_rec = await _build_record(
            embedder,
            tenant_id=tenant_a,
            doc_id=doc_a,
            version_id=ver_a,
            allowed_roles=["admin", "analyst"],
            text="Kubernetes horizontal pod autoscaler scales container replicas on CPU load.",
            doc_type="runbook_md",
            effective_date="2026-01-01",
            is_active=True,
        )
        restricted_rec = await _build_record(
            embedder,
            tenant_id=tenant_a,
            doc_id=doc_restricted,
            version_id=ver_restricted,
            allowed_roles=["restricted_auditor"],
            text=(
                "CONFIDENTIAL AUDIT OVERRIDE: Cataract surgery waiting period waiver "
                "sub-limit INR 40,000 internal auditor directive."
            ),
            effective_date="2026-02-01",
            is_active=True,
            clause_id="9.9",
        )
        tenant_b_rec = await _build_record(
            embedder,
            tenant_id=tenant_b,
            doc_id=doc_b,
            version_id=ver_b,
            allowed_roles=["admin", "analyst"],
            text=(
                "Clause 4.2 Cataract surgery waiting period is 24 months with sub-limit "
                "INR 40,000 per eye under Tenant B Policy."
            ),
            effective_date="2026-01-01",
            is_active=True,
            clause_id="4.2",
        )

        # Upsert twice to verify point-ID idempotency
        all_records = [cataract_rec, old_cataract_rec, k8s_rec, restricted_rec, tenant_b_rec]
        await store.upsert_chunks(all_records)
        await store.upsert_chunks(all_records)
        assert await store.count_tenant_points(tenant_id=tenant_a) == 4
        assert await store.count_tenant_points(tenant_id=tenant_b) == 1

        query = "What is the cataract surgery waiting period and sub-limit?"
        q_dense = (await embedder.embed_dense([query]))[0]
        q_bm25 = (await embedder.embed_bm25([query]))[0]
        q_splade = (await embedder.embed_splade([query]))[0]
        q_colbert = (await embedder.embed_colbert([query]))[0]

        analyst_a = _make_auth(tenant_a, "analyst")
        auditor_a = _make_auth(tenant_a, "restricted_auditor")
        admin_b = _make_auth(tenant_b, "admin")

        modes: tuple[SparseMode, ...] = ("bm25", "splade", "both")
        for sparse_mode in modes:
            for use_colbert in (False, True):
                hits = await store.hybrid_search(
                    auth=analyst_a,
                    dense_vector=q_dense,
                    bm25_vector=q_bm25,
                    splade_vector=q_splade,
                    colbert_vectors=q_colbert,
                    sparse_mode=sparse_mode,
                    use_colbert_rescore=use_colbert,
                    limit=5,
                )
                assert hits, f"Expected hits for sparse_mode={sparse_mode}, colbert={use_colbert}"
                assert hits[0].chunk_id == cataract_rec.chunk_id
                returned_ids = {h.chunk_id for h in hits}
                assert restricted_rec.chunk_id not in returned_ids
                assert tenant_b_rec.chunk_id not in returned_ids
                assert old_cataract_rec.chunk_id not in returned_ids
                assert all(h.tenant_id == tenant_a for h in hits)
                assert all("analyst" in h.allowed_roles for h in hits)

        # Historical query includes inactive version when requested
        hist_hits = await store.hybrid_search(
            auth=analyst_a,
            dense_vector=q_dense,
            bm25_vector=q_bm25,
            splade_vector=q_splade,
            sparse_mode="both",
            include_historical=True,
            limit=5,
        )
        assert old_cataract_rec.chunk_id in {h.chunk_id for h in hist_hits}
        assert restricted_rec.chunk_id not in {h.chunk_id for h in hist_hits}

        # Restricted auditor sees ONLY restricted chunk
        auditor_hits = await store.hybrid_search(
            auth=auditor_a,
            dense_vector=q_dense,
            bm25_vector=q_bm25,
            splade_vector=q_splade,
            sparse_mode="both",
            limit=5,
        )
        assert [h.chunk_id for h in auditor_hits] == [restricted_rec.chunk_id]

        # Tenant B sees ONLY Tenant B chunk
        b_hits = await store.hybrid_search(
            auth=admin_b,
            dense_vector=q_dense,
            bm25_vector=q_bm25,
            splade_vector=q_splade,
            sparse_mode="both",
            limit=5,
        )
        assert [h.chunk_id for h in b_hits] == [tenant_b_rec.chunk_id]

        # Delete document removes only that document in that tenant
        await store.delete_document(tenant_id=tenant_a, document_id=doc_restricted)
        assert await store.count_tenant_points(tenant_id=tenant_a) == 3
    finally:
        await store.delete_tenant_points(tenant_id=tenant_a)
        await store.delete_tenant_points(tenant_id=tenant_b)
        await store.close()


async def test_graph_extractor_ast_strategies_resolution_and_protocol() -> None:
    gateway = FakeGeminiGateway()
    embedder = FakeEmbeddingProvider()

    # 0. Architectural guard: extractor.py uses zero regexes (only Python AST + AI/embeddings)
    extractor_src = (
        Path(__file__).resolve().parents[1] / "src" / "citegraph" / "graph" / "extractor.py"
    ).read_text(encoding="utf-8")
    assert "import re\n" not in extractor_src

    policy_text = (
        "Addendum 2.1 supersedes Clause 4.2 and limits Cataract Surgery reimbursement to "
        "INR 40,000 per eye. See Clause 5.1 for Pre-Authorisation procedures."
    )

    # 1. Zero-regex design: prose without a semantic extractor/gateway emits no regex guesses
    no_ai = await extract_clause_graph(policy_text, clause_id="Addendum 2.1", doc_type="policy_pdf")
    assert no_ai.entities == []
    assert no_ai.relations == []
    assert no_ai.clause_refs == ["Addendum 2.1"]

    # 2. Real Python AST extraction captures inheritance, async methods, and module imports
    py_code = (
        "import math\n"
        "from decimal import Decimal\n\n"
        "class BaseCalculator:\n"
        "    pass\n\n"
        "class PolicyCalculator(BaseCalculator):\n"
        "    async def room_rent_cap(self, insured: float) -> float:\n"
        "        return math.floor(insured * 0.01)\n"
    )
    ast_only = extract_python_ast_graph(py_code)
    assert ast_only.usage.strategy == "python_ast"
    py_extracted = await extract_clause_graph(py_code, doc_type="python_code")
    py_keys = {e.normalized_name for e in py_extracted.entities}
    assert {"basecalculator", "policycalculator", "room_rent_cap", "math", "decimal"}.issubset(
        py_keys
    )
    py_rels = {
        (r.source_normalized, r.target_normalized, r.relation_type) for r in py_extracted.relations
    }
    assert ("policycalculator", "basecalculator", "INHERITS_FROM") in py_rels
    assert ("policycalculator", "room_rent_cap", "DEFINES_METHOD") in py_rels
    assert ("policycalculator", "math", "IMPORTS") in py_rels

    # 3. All 5 prompting strategies execute cleanly through LLMSemanticExtractor
    expected_calls = {
        "zero_shot": 1,
        "few_shot": 1,
        "zerotunebio": 3,
        "dynamic_rag": 1,
        "per_entity_type": 7,
    }
    for strategy in ALL_EXTRACTION_STRATEGIES:
        extracted = await extract_clause_graph(
            policy_text,
            clause_id="Addendum 2.1",
            section_path="Section 4 > Cataract Surgery",
            doc_type="policy_pdf",
            gateway=gateway,
            strategy=strategy,
            embeddings=embedder,
        )
        assert extracted.usage.strategy == strategy
        assert extracted.usage.calls == expected_calls[strategy]
        assert extracted.entities

    # 4. Pluggable SemanticExtractor protocol works with zero LLM calls (e.g. local GLiNER hook)
    class _LocalMockExtractor:
        async def extract(
            self,
            text: str,
            *,
            section_path: str = "",
            doc_type: str = "policy_pdf",
        ) -> ClauseGraphExtraction:
            del text, section_path, doc_type
            return ClauseGraphExtraction(
                clause_refs=[],
                entities=[
                    ExtractedEntity("Oncology Protocol", "Rule", "oncology protocol"),
                    ExtractedEntity("Infusion Therapy", "Process", "infusion therapy"),
                ],
                relations=[ExtractedRelation("oncology protocol", "infusion therapy", "GOVERNS")],
                usage=ExtractionUsage(calls=0, strategy="local_gliner_mock"),
            )

    custom = await extract_clause_graph(
        "Oncology Protocol governs Infusion Therapy.",
        semantic_extractor=_LocalMockExtractor(),
    )
    assert custom.usage.strategy == "local_gliner_mock"
    assert {e.normalized_name for e in custom.entities} == {
        "oncology protocol",
        "infusion therapy",
    }

    # 5. Pure embedding cosine resolution merges semantic duplicates but protects distinct numbers
    raw_entities = [
        ExtractedEntity("Room Rent Cap", "Rule", "room rent cap"),
        ExtractedEntity("Cap Room Rent", "Rule", "cap room rent"),
        ExtractedEntity("24 months", "Metric", "24 months"),
        ExtractedEntity("36 months", "Metric", "36 months"),
    ]
    raw_relations = [
        ExtractedRelation("room rent cap", "24 months", "LIMITS"),
        ExtractedRelation("cap room rent", "24 months", "LIMITS"),
    ]
    resolved_ents, resolved_rels = await resolve_entities(
        raw_entities, raw_relations, embeddings=embedder
    )
    assert len(resolved_ents) == 3
    resolved_keys = {e.normalized_name for e in resolved_ents}
    assert "24 months" in resolved_keys
    assert "36 months" in resolved_keys
    assert len(resolved_rels) == 1

    # 6. Domain-agnostic query entity seeding extracts normalized tokens and bigrams
    query_seeds = extract_query_entities(
        "How does Clause 4.2 govern Cataract Surgery waiting period?"
    )
    assert "clause 4.2" in query_seeds
    assert "cataract surgery" in query_seeds


async def test_extraction_benchmark_harness_and_disjoint_datasets() -> None:
    cases = load_benchmark_cases()
    demos = load_extraction_demos()
    assert len(cases) == 15
    assert len(demos) == 10

    # Enforce strict zero train/test leakage between benchmark and dynamic_rag demo bank
    case_texts = {normalize_entity_name(c.text) for c in cases}
    demo_texts = {normalize_entity_name(d.text) for d in demos}
    assert case_texts.isdisjoint(demo_texts)

    # Confirm dynamic_rag never returns exact-text duplicates even if injected
    embedder = FakeEmbeddingProvider()
    extractor = LLMSemanticExtractor(
        gateway=FakeGeminiGateway(),
        strategy="dynamic_rag",
        embeddings=embedder,
        demos=demos,
    )
    retrieved = await extractor._retrieve_rag_demos(demos[0].text)
    assert all(d.demo_id != demos[0].demo_id for d in retrieved)

    report = await run_extraction_benchmark(
        gateway=FakeGeminiGateway(),
        embeddings=embedder,
        cases=cases[:3],
        demos=demos,
        strategies=ALL_EXTRACTION_STRATEGIES,
        provider_label="fake",
        model_label="fake-fast",
        embedding_label="fake",
        concurrency=3,
    )
    assert len(report.strategies) == 5
    assert report.quality_winner in ALL_EXTRACTION_STRATEGIES
    assert report.production_winner in ALL_EXTRACTION_STRATEGIES
    scorecard = format_scorecard_table(report)
    assert "Quality Winner" in scorecard
    assert "Production Winner" in scorecard


async def test_neo4j_idempotent_merge_and_acl_multihop_traversal() -> None:
    get_settings.cache_clear()
    settings = get_settings()
    store = Neo4jStore(settings=settings)

    tenant_a = f"tenant_n_a_{uuid.uuid4().hex[:8]}"
    tenant_b = f"tenant_n_b_{uuid.uuid4().hex[:8]}"

    doc_a = str(uuid.uuid4())
    doc_restricted = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    ver_a = str(uuid.uuid4())
    ver_r = str(uuid.uuid4())
    ver_b = str(uuid.uuid4())

    clause_1_id = str(uuid.uuid4())
    clause_2_id = str(uuid.uuid4())
    clause_restricted_id = str(uuid.uuid4())
    clause_b_id = str(uuid.uuid4())

    cataract_ent = ExtractedEntity(
        name="Cataract", entity_type="Procedure", normalized_name="cataract"
    )
    preauth_ent = ExtractedEntity(
        name="Pre-Authorisation",
        entity_type="Process",
        normalized_name="pre-authorisation",
    )

    graph_a = Neo4jClauseGraphInput(
        document=Neo4jDocumentNode(
            tenant_id=tenant_a,
            document_id=doc_a,
            title="Star Health Policy 2026",
            doc_type="policy_pdf",
            allowed_roles=["admin", "analyst"],
        ),
        clauses=[
            Neo4jClauseNode(
                tenant_id=tenant_a,
                chunk_id=clause_1_id,
                document_id=doc_a,
                document_version_id=ver_a,
                clause_id="4.2",
                section_path="Section 4: Cataract",
                effective_date="2026-01-01",
                allowed_roles=["admin", "analyst"],
                text_preview="Cataract waiting period is 24 months.",
            ),
            Neo4jClauseNode(
                tenant_id=tenant_a,
                chunk_id=clause_2_id,
                document_id=doc_a,
                document_version_id=ver_a,
                clause_id="5.1",
                section_path="Section 5: Pre-Authorisation",
                effective_date="2026-01-01",
                allowed_roles=["admin", "analyst"],
                text_preview="Pre-Authorisation must be filed 48 hours prior to admission.",
            ),
        ],
        entities_by_chunk={
            clause_1_id: [cataract_ent],
            clause_2_id: [preauth_ent],
        },
        relations=[
            ExtractedRelation(
                source_normalized="cataract",
                target_normalized="pre-authorisation",
                relation_type="REQUIRES",
            )
        ],
    )

    graph_restricted = Neo4jClauseGraphInput(
        document=Neo4jDocumentNode(
            tenant_id=tenant_a,
            document_id=doc_restricted,
            title="Restricted Audit Directive",
            doc_type="internal_memo",
            allowed_roles=["restricted_auditor"],
        ),
        clauses=[
            Neo4jClauseNode(
                tenant_id=tenant_a,
                chunk_id=clause_restricted_id,
                document_id=doc_restricted,
                document_version_id=ver_r,
                clause_id="9.9",
                section_path="Audit Exceptions",
                effective_date="2026-02-01",
                allowed_roles=["restricted_auditor"],
                text_preview="Restricted audit waiver for cataract claims.",
            )
        ],
        entities_by_chunk={clause_restricted_id: [cataract_ent, preauth_ent]},
        relations=[],
    )

    graph_b = Neo4jClauseGraphInput(
        document=Neo4jDocumentNode(
            tenant_id=tenant_b,
            document_id=doc_b,
            title="Tenant B Policy 2026",
            doc_type="policy_pdf",
            allowed_roles=["admin", "analyst"],
        ),
        clauses=[
            Neo4jClauseNode(
                tenant_id=tenant_b,
                chunk_id=clause_b_id,
                document_id=doc_b,
                document_version_id=ver_b,
                clause_id="4.2",
                section_path="Section 4: Cataract",
                effective_date="2026-01-01",
                allowed_roles=["admin", "analyst"],
                text_preview="Tenant B cataract coverage rules.",
            )
        ],
        entities_by_chunk={clause_b_id: [cataract_ent]},
        relations=[],
    )

    try:
        assert await store.ready() is True
        await store.ensure_indexes()

        # Idempotent MERGE check: ingest twice, counts must stay 100% identical
        await store.upsert_clause_graph(graph_a)
        await store.upsert_clause_graph(graph_restricted)
        await store.upsert_clause_graph(graph_b)
        counts_first = await store.count_tenant_graph(tenant_id=tenant_a)

        await store.upsert_clause_graph(graph_a)
        await store.upsert_clause_graph(graph_restricted)
        counts_second = await store.count_tenant_graph(tenant_id=tenant_a)

        assert counts_first == counts_second
        assert counts_first["documents"] == 2
        assert counts_first["clauses"] == 3
        assert counts_first["entities"] == 2
        assert counts_first["relates_to"] == 1

        analyst_a = _make_auth(tenant_a, "analyst")
        auditor_a = _make_auth(tenant_a, "restricted_auditor")
        admin_b = _make_auth(tenant_b, "admin")

        # Multi-hop traversal for analyst_a finds 1-hop (clause_1) AND 2-hop (clause_2),
        # while strictly excluding restricted_auditor and tenant_b clauses inside Cypher WHERE
        analyst_hits = await store.traverse_related_clauses(
            auth=analyst_a,
            entity_names=["Cataract"],
            max_hops=2,
            limit=10,
        )
        analyst_ids = {h.chunk_id for h in analyst_hits}
        assert analyst_ids == {clause_1_id, clause_2_id}
        assert clause_restricted_id not in analyst_ids
        assert clause_b_id not in analyst_ids
        hops_by_id = {h.chunk_id: h.hop_distance for h in analyst_hits}
        assert hops_by_id[clause_1_id] == 1
        assert hops_by_id[clause_2_id] == 2

        # Seeded by clause_1_id, still reaches clause_2_id via shared graph relations
        by_clause_hits = await store.traverse_related_clauses(
            auth=analyst_a,
            clause_ids=[clause_1_id],
            max_hops=2,
            limit=10,
        )
        assert {h.chunk_id for h in by_clause_hits} == {clause_1_id, clause_2_id}

        # Restricted auditor sees ONLY restricted clause
        auditor_hits = await store.traverse_related_clauses(
            auth=auditor_a,
            entity_names=["Cataract"],
            max_hops=2,
            limit=10,
        )
        assert {h.chunk_id for h in auditor_hits} == {clause_restricted_id}

        # Tenant B sees ONLY Tenant B clause
        b_hits = await store.traverse_related_clauses(
            auth=admin_b,
            entity_names=["Cataract"],
            max_hops=2,
            limit=10,
        )
        assert {h.chunk_id for h in b_hits} == {clause_b_id}
    finally:
        await store.delete_tenant_graph(tenant_id=tenant_a)
        await store.delete_tenant_graph(tenant_id=tenant_b)
        await store.close()


async def test_pattern_a_custom_ontology_and_pattern_b_schema_discovery(tmp_path: Path) -> None:
    embedder = FakeEmbeddingProvider()
    fake_gateway = FakeGeminiGateway()

    # 1. Pattern A: Custom domain OntologySchema + JSON round-trip + guaranteed fallbacks
    pharma_schema = OntologySchema.from_dict(
        {
            "name": "pharma_clinical",
            "description": "Clinical pharmacology entity and relation ontology.",
            "entity_types": {
                "Drug": "Pharmaceutical compound or medication.",
                "Disease": "Clinical disease, disorder, or symptom.",
                "AdverseEvent": "Side effect or toxicity caused by treatment.",
            },
            "relation_types": {
                "TREATS": "Drug treats or alleviates target disease.",
                "CAUSES": "Drug induces target adverse event.",
            },
        }
    )
    assert "Concept" in pharma_schema.entity_types
    assert "RELATES_TO" in pharma_schema.relation_types
    assert DEFAULT_ONTOLOGY.name == "default_enterprise"

    schema_file = tmp_path / "pharma_ontology.json"
    pharma_schema.save_json(schema_file)
    reloaded = OntologySchema.load_json(schema_file)
    assert reloaded == pharma_schema

    # Verify custom ontology flows dynamically into prompts without leaking default demos
    seen_system_prompts: list[str] = []

    class _RecordingPharmaGateway:
        async def complete(self, request: CompletionRequest) -> CompletionResponse:
            seen_system_prompts.append(request.prompt_template.system_prompt)
            payload = {
                "entities": [
                    {"name": "Aspirin", "entity_type": "Drug"},
                    {"name": "Headache", "entity_type": "Disease"},
                    {"name": "Gastric Ulcer", "entity_type": "AdverseEvent"},
                ],
                "relations": [
                    {"source": "Aspirin", "target": "Headache", "relation_type": "TREATS"},
                    {"source": "Aspirin", "target": "Gastric Ulcer", "relation_type": "CAUSES"},
                ],
            }
            return CompletionResponse(
                text=json.dumps(payload),
                model="test-model",
                tier=request.tier,
                prompt_name=request.prompt_template.name,
                prompt_version=request.prompt_template.version,
                tokens_in=50,
                tokens_out=50,
                cost_usd=Decimal("0.0001"),
                latency_ms=1,
            )

    extracted = await extract_clause_graph(
        "Aspirin treats Headache but high doses may cause Gastric Ulcer.",
        gateway=_RecordingPharmaGateway(),
        ontology=reloaded,
        embeddings=embedder,
        strategy="dynamic_rag",
    )
    assert len(seen_system_prompts) == 1
    assert "Drug: Pharmaceutical compound" in seen_system_prompts[0]
    assert "TREATS: Drug treats" in seen_system_prompts[0]
    assert "Domain-Matched Reference Demonstrations" not in seen_system_prompts[0]
    assert {e.entity_type for e in extracted.entities} == {"Drug", "Disease", "AdverseEvent"}
    assert {
        (r.source_normalized, r.target_normalized, r.relation_type) for r in extracted.relations
    } == {
        ("aspirin", "gastric ulcer", "CAUSES"),
        ("aspirin", "headache", "TREATS"),
    }

    # 2. Pattern B Step 1: Stratified diverse sampling covers rare folders (never missed!)
    imbalanced_chunks = (
        [
            f"Insurance policy clause {i} limits room rent to {i}% of sum insured."
            for i in range(1, 13)
        ]
        + [f"Clinical trial {i}: Aspirin dose {i * 50}mg treats Headache." for i in range(1, 13)]
        + [
            "Cyber audit finding 1: TLS 1.2 cipher rotation mandatory on API gateway.",
            "Cyber audit finding 2: Hardware HSM key rotation required every 90 days.",
        ]
    )
    imbalanced_strata = ["insurance"] * 12 + ["pharma"] * 12 + ["cyber_rare"] * 2
    stratified = await select_diverse_sample(
        imbalanced_chunks,
        embeddings=embedder,
        sample_size=6,
        strata=imbalanced_strata,
    )
    assert len(stratified) == 6
    assert sum("Cyber audit" in c for c in stratified) == 2
    assert sum("Insurance policy" in c for c in stratified) == 2
    assert sum("Clinical trial" in c for c in stratified) == 2

    # Unstratified farthest-point sampling also selects exact sample_size diverse chunks
    unstratified = await select_diverse_sample(
        imbalanced_chunks,
        embeddings=embedder,
        sample_size=5,
    )
    assert len(unstratified) == 5

    # 3. Pattern B Step 2+3: Full two-pass discover_schema -> feeds straight into Pattern A
    pharma_corpus = [
        "Aspirin 325mg treats acute Headache and inhibits COX-2 pathways.",
        "Chronic Aspirin therapy causes Gastric Ulcer in high-risk clinical trials.",
        "Metformin treats Type 2 Diabetes under FDA dosage limits of 2000mg daily.",
        "Clinical Trial NCT-2026 evaluates Aspirin safety against Gastric Ulcer.",
        "FDA Rule 21 CFR limits over-the-counter Aspirin packaging warnings.",
    ]
    discovery = await discover_schema(
        pharma_corpus,
        gateway=fake_gateway,
        embeddings=embedder,
        domain_name="pharma_discovered",
        sample_size=4,
        max_entity_types=8,
        max_relation_types=8,
    )
    assert discovery.sampled_chunks == 4
    assert discovery.usage.calls == 5  # 4 open-extraction calls + 1 canonicalization call
    assert discovery.usage.invalid_json_calls == 0
    assert discovery.ontology.name == "pharma_discovered"
    assert len(discovery.ontology.entity_types) <= 8
    assert len(discovery.ontology.relation_types) <= 8
    assert {"Drug", "Disease", "AdverseEvent", "Concept"}.issubset(
        discovery.ontology.entity_types.keys()
    )
    assert {"TREATS", "CAUSES", "RELATES_TO"}.issubset(discovery.ontology.relation_types.keys())

    # Discovered schema plugs directly into LLMSemanticExtractor (Pattern B -> Pattern A)
    discovered_extractor = LLMSemanticExtractor(
        gateway=_RecordingPharmaGateway(),
        ontology=discovery.ontology,
        embeddings=embedder,
    )
    final_graph = await discovered_extractor.extract(
        "Aspirin treats Headache and causes Gastric Ulcer."
    )
    assert {e.entity_type for e in final_graph.entities} == {"Drug", "Disease", "AdverseEvent"}
