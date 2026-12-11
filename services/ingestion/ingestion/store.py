"""Qdrant access for ingestion: sharded + replicated collections, failover
across cluster nodes, idempotent upserts and version swaps."""
from __future__ import annotations

import logging
import time

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from ragcommon.config import env_int, env_list
from ragcommon.metrics import QDRANT_ERRORS

log = logging.getLogger("ingestion.store")

QDRANT_URLS = env_list("QDRANT_URLS", "http://qdrant-1:6333,http://qdrant-2:6333,http://qdrant-3:6333")
SHARDS = env_int("QDRANT_SHARDS", 3)
REPLICATION = env_int("QDRANT_REPLICATION_FACTOR", 2)
WRITE_CONSISTENCY = env_int("QDRANT_WRITE_CONSISTENCY", 1)
TIMEOUT_S = env_int("QDRANT_TIMEOUT_S", 30)

NODE_COOLDOWN_S = env_int("QDRANT_NODE_COOLDOWN_S", 30)

_clients = [QdrantClient(url=url, timeout=TIMEOUT_S) for url in QDRANT_URLS]
_down_until = [0.0] * len(_clients)


def call(operation: str, fn, attempts_per_node: int = 2):
    """Run fn(client) on a working node: healthy nodes first, bounded retries per node.

    A node that fails is skipped for NODE_COOLDOWN_S, so a dead node does not
    slow down every following call (it is still tried last as a fallback).
    """
    now = time.monotonic()
    order = sorted(range(len(_clients)), key=lambda i: _down_until[i] > now)
    last: Exception | None = None
    for index in order:
        client = _clients[index]
        for attempt in range(attempts_per_node):
            try:
                result = fn(client)
                _down_until[index] = 0.0
                return result
            except Exception as exc:
                last = exc
                QDRANT_ERRORS.labels(QDRANT_URLS[index], operation).inc()
                log.warning(
                    "qdrant call failed",
                    extra={"node": QDRANT_URLS[index], "operation": operation, "attempt": attempt + 1, "error": repr(exc)[:200]},
                )
                if attempt + 1 < attempts_per_node:
                    time.sleep(0.5 * (attempt + 1))
        _down_until[index] = time.monotonic() + NODE_COOLDOWN_S
    raise RuntimeError(f"Qdrant unavailable for {operation}: {last!r}")


def ensure_collection(name: str, dim: int) -> None:
    def _ensure(client: QdrantClient) -> None:
        if client.collection_exists(name):
            return
        try:
            client.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
                shard_number=SHARDS,
                replication_factor=REPLICATION,
                write_consistency_factor=WRITE_CONSISTENCY,
            )
            for field in ("doc_id", "doc_name", "policy_type"):
                client.create_payload_index(name, field_name=field, field_schema=qm.PayloadSchemaType.KEYWORD)
            log.info(
                "collection created",
                extra={"collection": name, "dim": dim, "shards": SHARDS, "replication": REPLICATION},
            )
        except Exception as exc:
            # another worker created it a moment earlier
            if client.collection_exists(name):
                return
            raise exc

    call("ensure_collection", _ensure)


def count_doc_points(collection: str, doc_id: str) -> int:
    def _count(client: QdrantClient) -> int:
        if not client.collection_exists(collection):
            return 0
        flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
        return client.count(collection, count_filter=flt, exact=True).count

    return call("count", _count)


def upsert(collection: str, points: list[qm.PointStruct]) -> None:
    call("upsert", lambda c: c.upsert(collection_name=collection, points=points, wait=True))


def delete_doc(collection: str, doc_id: str) -> None:
    flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
    call(
        "delete",
        lambda c: c.delete(collection_name=collection, points_selector=qm.FilterSelector(filter=flt), wait=True),
    )


def collection_stats(collection: str) -> dict:
    def _stats(client: QdrantClient) -> dict:
        info = client.get_collection(collection)
        return {
            "points": info.points_count,
            "indexed_vectors": info.indexed_vectors_count,
            "status": str(info.status),
            "shards": info.config.params.shard_number,
            "replication_factor": info.config.params.replication_factor,
        }

    return call("stats", _stats)
