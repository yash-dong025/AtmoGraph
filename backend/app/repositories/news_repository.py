"""Persist provenance and unverified news signals without assigning risk."""
import json
from app.database.neo4j_connection import db


def store_analysis(article: dict, annotation: dict, matches: list, signals: list):
    db.query("""
        MERGE (a:NewsArticle {id:$article_id})
        SET a.title=$title, a.description=$description, a.source=$source,
            a.url=$url, a.source_type=$source_type, a.published_at=$published_at,
            a.annotation_json=$annotation, a.matches_json=$matches
    """, {
        **{key: article.get(key) for key in ["article_id", "title", "description", "source", "url", "source_type", "published_at"]},
        "annotation": json.dumps(annotation), "matches": json.dumps(matches),
    }, read=False)
    if signals:
        db.query("""
            UNWIND $signals AS item
            MATCH (a:NewsArticle {id:$article_id})
            MERGE (s:NewsSignal {id:item.id})
            SET s.kind=item.kind, s.evidence=item.evidence,
                s.verification_status='unverified', s.detection_method='keyword_rule_v1'
            MERGE (s)-[:FROM_ARTICLE]->(a)
            WITH s, item
            OPTIONAL MATCH (s)-[old:MENTIONS]->(:Entity)
            DELETE old
            WITH DISTINCT s, item
            UNWIND item.entity_ids AS entity_id
            MATCH (e:Entity {id:entity_id})
            MERGE (s)-[:MENTIONS]->(e)
        """, {"article_id": article["article_id"], "signals": signals}, read=False)


def list_signals(limit: int = 50):
    return db.query("""
        MATCH (s:NewsSignal)-[:FROM_ARTICLE]->(a:NewsArticle)
        OPTIONAL MATCH (s)-[:MENTIONS]->(e:Entity)
        RETURN s.id AS id, s.kind AS kind, s.evidence AS evidence,
               s.verification_status AS verification_status,
               s.detection_method AS detection_method,
               a.id AS article_id, a.title AS title, a.url AS url,
               a.source AS source, a.source_type AS source_type,
               a.published_at AS published_at,
               collect(DISTINCT e.id) AS entity_ids
        ORDER BY article_id DESC, kind LIMIT $limit
    """, {"limit": limit})
