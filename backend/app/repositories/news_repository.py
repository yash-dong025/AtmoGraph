"""Persist provenance and unverified news signals without assigning risk."""
import json
import hashlib
from app.database.neo4j_connection import db
from app.models.news_models import article_content_hash


class NewsIdentityConflict(ValueError):
    """The immutable graph article identity conflicts with canonical NLP data."""


class MissingGraphEntity(ValueError):
    """A mentioned entity disappeared before the snapshot could be committed."""


def analysis_revision(article: dict, annotation: dict, matches: list, signals: list) -> str:
    stable_annotation = {key: value for key, value in annotation.items() if key != "extracted_at"}
    payload = {"article": article, "annotation": stable_annotation, "matches": matches, "signals": signals}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def store_analysis(article: dict, annotation: dict, matches: list, signals: list):
    """Commit one complete article/signal snapshot or leave the old one intact.

    Locking the article before inspecting/replacing its snapshot serializes
    concurrent analyses of the same ID. The managed transaction retries only
    database work, never the external NLP request.
    """
    revision = analysis_revision(article, annotation, matches, signals)
    params = {
        **{key: article.get(key) for key in ["article_id", "title", "description", "source", "url", "source_type", "published_at", "ingested_at"]},
        "content_hash": article["content_hash"], "analysis_revision": revision,
        "annotation": json.dumps(annotation, allow_nan=False), "matches": json.dumps(matches, allow_nan=False),
    }
    expected_hash = article_content_hash(article["title"], article.get("description", ""))
    if params["content_hash"] != expected_hash:
        raise NewsIdentityConflict("Article content hash does not match its canonical text")
    ids = sorted({entity_id for signal in signals for entity_id in signal["entity_ids"]})
    signal_ids = [signal["id"] for signal in signals]
    if len(set(signal_ids)) != len(signal_ids) or any(
        signal["id"] != f"{article['article_id']}:{signal['kind']}" for signal in signals
    ):
        raise NewsIdentityConflict("Signal IDs must be unique and belong to their article")

    def write(tx):
        old = tx.run("""
            MERGE (a:NewsArticle {id:$article_id})
            SET a._analysis_lock=coalesce(a._analysis_lock,0)+1
            RETURN properties(a) AS article
        """, article_id=article["article_id"]).single()["article"]
        # Old graph records predate content_hash. Backfill only when their
        # preserved text/origin already agrees, never by replacing old data.
        old_hash = old.get("content_hash")
        if old_hash is None and "title" in old:
            old_hash = article_content_hash(old["title"], old.get("description", ""))
        if old_hash is not None and old_hash != params["content_hash"]:
            raise NewsIdentityConflict("Article ID already exists with different canonical content")
        for field in ("source_type", "source", "url", "published_at"):
            if field in old and old[field] != article.get(field):
                raise NewsIdentityConflict(f"Article ID already exists with different canonical {field}")
        if ids:
            # Acquire entity write locks in stable ID order, so deletion cannot
            # race validation and silently drop a mention before commit.
            found = tx.run("""
                UNWIND $ids AS entity_id
                MATCH (e:Entity {id:entity_id})
                SET e._news_lock=coalesce(e._news_lock,0)+1
                RETURN collect(e.id) AS ids
            """, ids=ids).single()["ids"]
            if set(found) != set(ids):
                raise MissingGraphEntity("A matched graph entity is no longer available; retry analysis")
        tx.run("""
            MATCH (a:NewsArticle {id:$article_id})
            SET a.title=$title, a.description=$description, a.source=$source,
                a.url=$url, a.source_type=$source_type, a.published_at=$published_at,
                a.ingested_at=coalesce(a.ingested_at,$ingested_at),
                a.content_hash=$content_hash, a.annotation_json=$annotation,
                a.matches_json=$matches, a.analysis_revision=$analysis_revision,
                a.analysis_status='committed'
        """, **params).consume()
        # Reconcile the complete prior signal set, including the empty case.
        # Deletion is scoped to this article's derived signals, not source data.
        tx.run("""
            MATCH (s:NewsSignal)-[:FROM_ARTICLE]->(a:NewsArticle {id:$article_id})
            WHERE NOT s.id IN $signal_ids
            DETACH DELETE s
        """, article_id=article["article_id"], signal_ids=signal_ids).consume()
        if signals:
            tx.run("""
                UNWIND $signals AS item
                MATCH (a:NewsArticle {id:$article_id})
                MERGE (s:NewsSignal {id:item.id})
                SET s.kind=item.kind, s.evidence=item.evidence,
                    s.verification_status='unverified', s.detection_method=item.detection_method,
                    s.analysis_revision=$analysis_revision
                MERGE (s)-[:FROM_ARTICLE]->(a)
                WITH s, item
                OPTIONAL MATCH (s)-[old:MENTIONS]->(:Entity)
                DELETE old
                WITH DISTINCT s, item
                UNWIND item.entity_ids AS entity_id
                MATCH (e:Entity {id:entity_id})
                MERGE (s)-[:MENTIONS]->(e)
            """, article_id=article["article_id"], signals=signals, analysis_revision=revision).consume()
        return {"analysis_revision": revision, "article_id": article["article_id"]}

    return db.write_transaction(write)


def list_signals(limit: int = 50, *, source_type: str | None = None, offset: int = 0):
    return db.query("""
        MATCH (s:NewsSignal)-[:FROM_ARTICLE]->(a:NewsArticle)
        WHERE ($source_type IS NULL OR a.source_type=$source_type)
        OPTIONAL MATCH (s)-[:MENTIONS]->(e:Entity)
        RETURN s.id AS id, s.kind AS kind, s.evidence AS evidence,
               s.verification_status AS verification_status,
               s.detection_method AS detection_method,
               a.id AS article_id, a.title AS title, a.url AS url,
               a.source AS source, a.source_type AS source_type,
               a.published_at AS published_at, a.ingested_at AS ingested_at,
               collect(DISTINCT e.id) AS entity_ids
        ORDER BY published_at IS NULL ASC,
                 CASE WHEN published_at IS NOT NULL THEN datetime(published_at).epochMillis END DESC,
                 coalesce(datetime(ingested_at).epochMillis,0) DESC,
                 article_id ASC, kind ASC
        SKIP $offset LIMIT $limit
    """, {"limit": limit, "source_type": source_type, "offset": offset})
