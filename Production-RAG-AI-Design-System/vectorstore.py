"""Qdrant: one shared collection, two vectors per chunk, access control on every search.

  * Named vectors: `dense` (meaning, cosine) and `bm25` (sparse keywords; Qdrant applies IDF).
  * Payload per point: tenant_id, roles, source_id, doc_id (+ title, section_path for debugging),
    each filter field indexed so filtered search stays fast.
  * The app talks to an ALIAS ("chunks") that points at the real collection ("chunks_v1"). Moving to a
    new embedding model later = build "chunks_v2", then switch the alias in one step.
  * acl_filter() is the ONLY place search permissions are built. Every search takes its result.
"""

import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from embeddings import Sparse

FILTER_FIELDS = ("tenant_id", "source_id", "doc_id", "roles")
EVERYONE = "everyone"
BATCH = 64


@dataclass
class PointIn:
    chunk_id: str
    dense: list[float]
    sparse: Sparse
    payload: dict


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    score: float


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def acl_filter(tenant_id: str, roles: list[str], source_ids: list[str] | None = None,
               enforce: bool = True) -> models.Filter:
    """Tenant must match; the chunk's roles must include one of the caller's roles (or "everyone")."""
    must = [models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
    if enforce:
        allowed = sorted(set(roles) | {EVERYONE})
        must.append(models.FieldCondition(key="roles", match=models.MatchAny(any=allowed)))
    if source_ids:
        must.append(models.FieldCondition(key="source_id", match=models.MatchAny(any=list(source_ids))))
    return models.Filter(must=must)


def _doc_filter(doc_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])


class VectorStore:
    def __init__(self, client: QdrantClient, alias: str, collection: str, dim: int):
        self.client = client
        self.alias = alias
        self.collection = collection
        self.dim = dim

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={"dense": models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            for field in FILTER_FIELDS:
                self.client.create_payload_index(self.collection, field_name=field,
                                                 field_schema=models.PayloadSchemaType.KEYWORD)
        aliases = {a.alias_name: a.collection_name for a in self.client.get_aliases().aliases}
        if aliases.get(self.alias) != self.collection:
            self.client.update_collection_aliases(change_aliases_operations=[
                models.CreateAliasOperation(create_alias=models.CreateAlias(
                    collection_name=self.collection, alias_name=self.alias))
            ])

    def upsert(self, points: list[PointIn]) -> None:
        for start in range(0, len(points), BATCH):
            batch = points[start:start + BATCH]
            self.client.upsert(self.alias, wait=True, points=[
                models.PointStruct(
                    id=point_id(p.chunk_id),
                    vector={"dense": p.dense,
                            "bm25": models.SparseVector(indices=p.sparse.indices, values=p.sparse.values)},
                    payload={**p.payload, "chunk_id": p.chunk_id},
                ) for p in batch
            ])

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if chunk_ids:
            self.client.delete(self.alias, wait=True,
                               points_selector=models.PointIdsList(points=[point_id(c) for c in chunk_ids]))

    def delete_doc(self, doc_id: str) -> None:
        self.client.delete(self.alias, wait=True, points_selector=models.FilterSelector(filter=_doc_filter(doc_id)))

    def set_roles(self, doc_id: str, roles: list[str]) -> None:
        self.client.set_payload(self.alias, wait=True, payload={"roles": list(roles)}, points=_doc_filter(doc_id))

    def count_doc(self, doc_id: str) -> int:
        return self.client.count(self.alias, count_filter=_doc_filter(doc_id), exact=True).count

    def _search(self, query, using: str, flt: models.Filter, limit: int) -> list[Hit]:
        res = self.client.query_points(self.alias, query=query, using=using, query_filter=flt, limit=limit,
                                       with_payload=["chunk_id", "doc_id"])
        return [Hit(p.payload["chunk_id"], p.payload["doc_id"], p.score) for p in res.points]

    def search_dense(self, vector: list[float], flt: models.Filter, limit: int) -> list[Hit]:
        return self._search(vector, "dense", flt, limit)

    def search_sparse(self, sparse: Sparse, flt: models.Filter, limit: int) -> list[Hit]:
        if not sparse.indices:  # a question of only stopwords has no keyword vector
            return []
        return self._search(models.SparseVector(indices=sparse.indices, values=sparse.values), "bm25", flt, limit)
