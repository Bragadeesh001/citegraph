from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from neo4j import AsyncDriver, AsyncGraphDatabase

from citegraph.auth.dependencies import AuthContext
from citegraph.config import Settings, get_settings
from citegraph.graph.extractor import ExtractedEntity, ExtractedRelation, normalize_entity_name


@dataclass(frozen=True, slots=True)
class Neo4jDocumentNode:
    tenant_id: str
    document_id: str
    title: str
    doc_type: str
    allowed_roles: list[str]
    is_active: bool = True


@dataclass(frozen=True, slots=True)
class Neo4jClauseNode:
    tenant_id: str
    chunk_id: str
    document_id: str
    document_version_id: str
    clause_id: str | None
    section_path: str
    effective_date: str
    allowed_roles: list[str]
    is_active: bool = True
    text_preview: str = ""
    supersedes_chunk_id: str | None = None


@dataclass(frozen=True, slots=True)
class Neo4jClauseGraphInput:
    document: Neo4jDocumentNode
    clauses: list[Neo4jClauseNode]
    entities_by_chunk: dict[str, list[ExtractedEntity]] = field(default_factory=dict)
    relations: list[ExtractedRelation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class GraphTraversalHit:
    chunk_id: str
    document_id: str
    clause_id: str | None
    section_path: str
    effective_date: str
    matched_entities: list[str]
    hop_distance: int


class Neo4jStore:
    """Neo4j ACL knowledge graph store with idempotent MERGE and pre-filtered Cypher traversal."""

    def __init__(
        self,
        *,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        driver: AsyncDriver | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        if driver is not None:
            self._driver = driver
            self._owns_driver = False
        else:
            if uri and password:
                resolved_uri = uri
                resolved_user = user or cfg.neo4j_user
                resolved_password = password
            else:
                _, resolved_uri, resolved_user, resolved_password = cfg.require_vector_graph()
            self._driver = AsyncGraphDatabase.driver(
                resolved_uri,
                auth=(resolved_user, resolved_password),
            )
            self._owns_driver = True

    @property
    def driver(self) -> AsyncDriver:
        return self._driver

    async def close(self) -> None:
        if self._owns_driver:
            await self._driver.close()

    async def ready(self) -> bool:
        try:
            await self._driver.verify_connectivity()
            return True
        except Exception:
            return False

    async def ensure_indexes(self) -> None:
        statements = (
            "CREATE INDEX doc_tenant_id IF NOT EXISTS "
            "FOR (d:Document) ON (d.tenant_id, d.document_id)",
            "CREATE INDEX clause_tenant_chunk IF NOT EXISTS "
            "FOR (c:Clause) ON (c.tenant_id, c.chunk_id)",
            "CREATE INDEX entity_tenant_norm IF NOT EXISTS "
            "FOR (e:Entity) ON (e.tenant_id, e.normalized_name)",
        )
        async with self._driver.session() as session:
            for cypher in statements:
                await session.run(cypher)

    async def upsert_clause_graph(self, graph_input: Neo4jClauseGraphInput) -> None:
        """Idempotently MERGE Document, Clause, Entity nodes and relationships for a tenant."""
        doc = graph_input.document
        tenant_id = doc.tenant_id

        clause_rows: list[dict[str, Any]] = [
            {
                "chunk_id": cl.chunk_id,
                "document_id": cl.document_id,
                "document_version_id": cl.document_version_id,
                "clause_id": cl.clause_id,
                "section_path": cl.section_path,
                "effective_date": cl.effective_date,
                "allowed_roles": list(cl.allowed_roles),
                "is_active": cl.is_active,
                "text_preview": cl.text_preview[:240],
                "supersedes_chunk_id": cl.supersedes_chunk_id,
            }
            for cl in graph_input.clauses
        ]

        mention_rows: list[dict[str, str]] = []
        seen_mentions: set[tuple[str, str]] = set()
        for chunk_id, entities in graph_input.entities_by_chunk.items():
            for ent in entities:
                key = (chunk_id, ent.normalized_name)
                if key in seen_mentions:
                    continue
                seen_mentions.add(key)
                mention_rows.append(
                    {
                        "chunk_id": chunk_id,
                        "normalized_name": ent.normalized_name,
                        "name": ent.name,
                        "entity_type": ent.entity_type,
                    }
                )

        relation_rows: list[dict[str, str]] = []
        seen_rels: set[tuple[str, str, str]] = set()
        for rel in graph_input.relations:
            key_rel = (rel.source_normalized, rel.target_normalized, rel.relation_type)
            if key_rel in seen_rels or rel.source_normalized == rel.target_normalized:
                continue
            seen_rels.add(key_rel)
            relation_rows.append(
                {
                    "source_normalized": rel.source_normalized,
                    "target_normalized": rel.target_normalized,
                    "relation_type": rel.relation_type,
                }
            )

        async with self._driver.session() as session:
            await session.run(
                """
                MERGE (d:Document {tenant_id: $tenant_id, document_id: $document_id})
                SET d.title = $title,
                    d.doc_type = $doc_type,
                    d.allowed_roles = $allowed_roles,
                    d.is_active = $is_active
                """,
                tenant_id=tenant_id,
                document_id=doc.document_id,
                title=doc.title,
                doc_type=doc.doc_type,
                allowed_roles=list(doc.allowed_roles),
                is_active=doc.is_active,
            )

            if clause_rows:
                await session.run(
                    """
                    MATCH (d:Document {tenant_id: $tenant_id, document_id: $document_id})
                    UNWIND $clauses AS cl
                    MERGE (c:Clause {tenant_id: $tenant_id, chunk_id: cl.chunk_id})
                    SET c.document_id = cl.document_id,
                        c.document_version_id = cl.document_version_id,
                        c.clause_id = cl.clause_id,
                        c.section_path = cl.section_path,
                        c.effective_date = cl.effective_date,
                        c.allowed_roles = cl.allowed_roles,
                        c.is_active = cl.is_active,
                        c.text_preview = cl.text_preview
                    MERGE (d)-[:HAS_CLAUSE]->(c)
                    """,
                    tenant_id=tenant_id,
                    document_id=doc.document_id,
                    clauses=clause_rows,
                )

                supersedes_rows = [
                    {
                        "chunk_id": cl["chunk_id"],
                        "supersedes_chunk_id": cl["supersedes_chunk_id"],
                    }
                    for cl in clause_rows
                    if cl["supersedes_chunk_id"]
                ]
                if supersedes_rows:
                    await session.run(
                        """
                        UNWIND $links AS link
                        MATCH (newer:Clause {tenant_id: $tenant_id, chunk_id: link.chunk_id})
                        MATCH (older:Clause {
                            tenant_id: $tenant_id,
                            chunk_id: link.supersedes_chunk_id
                        })
                        MERGE (newer)-[:SUPERSEDES]->(older)
                        """,
                        tenant_id=tenant_id,
                        links=supersedes_rows,
                    )

            if mention_rows:
                await session.run(
                    """
                    UNWIND $mentions AS m
                    MATCH (c:Clause {tenant_id: $tenant_id, chunk_id: m.chunk_id})
                    MERGE (e:Entity {tenant_id: $tenant_id, normalized_name: m.normalized_name})
                    SET e.name = m.name,
                        e.entity_type = m.entity_type
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    tenant_id=tenant_id,
                    mentions=mention_rows,
                )

            if relation_rows:
                await session.run(
                    """
                    UNWIND $rels AS rel
                    MATCH (src:Entity {
                        tenant_id: $tenant_id,
                        normalized_name: rel.source_normalized
                    })
                    MATCH (dst:Entity {
                        tenant_id: $tenant_id,
                        normalized_name: rel.target_normalized
                    })
                    MERGE (src)-[:RELATES_TO {
                        tenant_id: $tenant_id,
                        relation_type: rel.relation_type
                    }]->(dst)
                    """,
                    tenant_id=tenant_id,
                    rels=relation_rows,
                )

    async def traverse_related_clauses(
        self,
        *,
        auth: AuthContext,
        entity_names: Sequence[str] = (),
        clause_ids: Sequence[str] = (),
        max_hops: int = 2,
        limit: int = 10,
        include_historical: bool = False,
    ) -> list[GraphTraversalHit]:
        """Multi-hop Cypher traversal enforcing tenant_id and allowed_roles inside WHERE."""
        if not auth.roles or limit <= 0:
            return []

        seed_entities = sorted(
            {normalize_entity_name(name) for name in entity_names if name and name.strip()}
        )
        seed_clauses = sorted({cid.strip() for cid in clause_ids if cid and cid.strip()})
        if not seed_entities and not seed_clauses:
            return []

        roles_list = list(auth.roles)
        rel_hops = 0 if max_hops <= 1 else 1
        hits_by_chunk: dict[str, GraphTraversalHit] = {}

        async with self._driver.session() as session:
            if seed_entities:
                entity_cypher = f"""
                    MATCH (seed:Entity {{tenant_id: $tenant_id}})
                    WHERE seed.normalized_name IN $seed_entities
                    MATCH p = (seed)-[:RELATES_TO*0..{rel_hops}]-(target:Entity {{
                        tenant_id: $tenant_id
                    }})
                    MATCH (c:Clause)-[:MENTIONS]->(target)
                    WHERE c.tenant_id = $tenant_id
                      AND any(r IN c.allowed_roles WHERE r IN $roles)
                      AND ($include_historical = true OR c.is_active = true)
                    RETURN c.chunk_id AS chunk_id,
                           c.document_id AS document_id,
                           c.clause_id AS clause_id,
                           c.section_path AS section_path,
                           c.effective_date AS effective_date,
                           collect(DISTINCT target.name) AS matched_entities,
                           min(length(p)) + 1 AS hop_distance
                    ORDER BY hop_distance ASC, c.effective_date DESC
                    LIMIT $limit
                """
                result = await session.run(
                    entity_cypher,
                    tenant_id=auth.tenant_id,
                    roles=roles_list,
                    seed_entities=seed_entities,
                    include_historical=include_historical,
                    limit=limit,
                )
                rows = await result.data()
                for row in rows:
                    cid = str(row["chunk_id"])
                    hits_by_chunk[cid] = GraphTraversalHit(
                        chunk_id=cid,
                        document_id=str(row["document_id"]),
                        clause_id=str(row["clause_id"]) if row.get("clause_id") else None,
                        section_path=str(row.get("section_path") or ""),
                        effective_date=str(row.get("effective_date") or ""),
                        matched_entities=[str(e) for e in row.get("matched_entities", [])],
                        hop_distance=int(row["hop_distance"]),
                    )

            if seed_clauses:
                clause_cypher = f"""
                    MATCH (seed_c:Clause)
                    WHERE seed_c.tenant_id = $tenant_id
                      AND any(r IN seed_c.allowed_roles WHERE r IN $roles)
                      AND (seed_c.chunk_id IN $seed_clauses OR seed_c.clause_id IN $seed_clauses)
                    MATCH (seed_c)-[:MENTIONS]->(e1:Entity {{tenant_id: $tenant_id}})
                    MATCH p = (e1)-[:RELATES_TO*0..{rel_hops}]-(e2:Entity {{
                        tenant_id: $tenant_id
                    }})
                    MATCH (c:Clause)-[:MENTIONS]->(e2)
                    WHERE c.tenant_id = $tenant_id
                      AND any(r IN c.allowed_roles WHERE r IN $roles)
                      AND ($include_historical = true OR c.is_active = true)
                    RETURN c.chunk_id AS chunk_id,
                           c.document_id AS document_id,
                           c.clause_id AS clause_id,
                           c.section_path AS section_path,
                           c.effective_date AS effective_date,
                           collect(DISTINCT e2.name) AS matched_entities,
                           min(length(p)) + 1 AS hop_distance
                    ORDER BY hop_distance ASC, c.effective_date DESC
                    LIMIT $limit
                """
                result = await session.run(
                    clause_cypher,
                    tenant_id=auth.tenant_id,
                    roles=roles_list,
                    seed_clauses=seed_clauses,
                    include_historical=include_historical,
                    limit=limit,
                )
                rows = await result.data()
                for row in rows:
                    cid = str(row["chunk_id"])
                    existing = hits_by_chunk.get(cid)
                    cand_hops = int(row["hop_distance"])
                    if existing is None or cand_hops < existing.hop_distance:
                        hits_by_chunk[cid] = GraphTraversalHit(
                            chunk_id=cid,
                            document_id=str(row["document_id"]),
                            clause_id=str(row["clause_id"]) if row.get("clause_id") else None,
                            section_path=str(row.get("section_path") or ""),
                            effective_date=str(row.get("effective_date") or ""),
                            matched_entities=[str(e) for e in row.get("matched_entities", [])],
                            hop_distance=cand_hops,
                        )

        ordered = sorted(
            hits_by_chunk.values(),
            key=lambda h: (h.hop_distance, h.effective_date),
        )
        # Sort by hop_distance ASC, effective_date DESC so fresher clauses win ties
        ordered = sorted(ordered, key=lambda h: h.effective_date, reverse=True)
        ordered = sorted(ordered, key=lambda h: h.hop_distance)
        return ordered[:limit]

    async def deactivate_version(
        self,
        *,
        tenant_id: str,
        document_version_id: str,
    ) -> None:
        async with self._driver.session() as session:
            await session.run(
                """
                MATCH (c:Clause {
                    tenant_id: $tenant_id,
                    document_version_id: $document_version_id
                })
                SET c.is_active = false
                """,
                tenant_id=tenant_id,
                document_version_id=document_version_id,
            )

    async def delete_document(self, *, tenant_id: str, document_id: str) -> None:
        async with self._driver.session() as session:
            await session.run(
                """
                MATCH (d:Document {tenant_id: $tenant_id, document_id: $document_id})
                OPTIONAL MATCH (d)-[:HAS_CLAUSE]->(c:Clause {tenant_id: $tenant_id})
                DETACH DELETE c, d
                """,
                tenant_id=tenant_id,
                document_id=document_id,
            )

    async def delete_tenant_graph(self, *, tenant_id: str) -> None:
        async with self._driver.session() as session:
            await session.run(
                """
                MATCH (n {tenant_id: $tenant_id})
                DETACH DELETE n
                """,
                tenant_id=tenant_id,
            )

    async def count_tenant_graph(self, *, tenant_id: str) -> dict[str, int]:
        async with self._driver.session() as session:
            res = await session.run(
                """
                CALL {
                    MATCH (d:Document {tenant_id: $tenant_id})
                    RETURN count(d) AS documents
                }
                CALL {
                    MATCH (c:Clause {tenant_id: $tenant_id})
                    RETURN count(c) AS clauses
                }
                CALL {
                    MATCH (e:Entity {tenant_id: $tenant_id})
                    RETURN count(e) AS entities
                }
                CALL {
                    MATCH (:Document {tenant_id: $tenant_id})-[r:HAS_CLAUSE]->(:Clause)
                    RETURN count(r) AS has_clause
                }
                CALL {
                    MATCH (:Clause {tenant_id: $tenant_id})-[r:MENTIONS]->(:Entity)
                    RETURN count(r) AS mentions
                }
                CALL {
                    MATCH (:Entity {tenant_id: $tenant_id})-[r:RELATES_TO]->(:Entity)
                    RETURN count(r) AS relates_to
                }
                RETURN documents, clauses, entities, has_clause, mentions, relates_to
                """,
                tenant_id=tenant_id,
            )
            record = await res.single()
            if record is None:
                return {
                    "documents": 0,
                    "clauses": 0,
                    "entities": 0,
                    "has_clause": 0,
                    "mentions": 0,
                    "relates_to": 0,
                }
            return {
                "documents": int(record["documents"]),
                "clauses": int(record["clauses"]),
                "entities": int(record["entities"]),
                "has_clause": int(record["has_clause"]),
                "mentions": int(record["mentions"]),
                "relates_to": int(record["relates_to"]),
            }
