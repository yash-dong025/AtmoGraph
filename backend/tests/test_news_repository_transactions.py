"""Managed transaction boundaries; live rollback is tested separately."""
import pytest
import hashlib

from app.database.neo4j_connection import Neo4jConnection
from app.repositories import news_repository


def test_repository_saves_snapshot_through_one_managed_transaction(monkeypatch):
    calls = []
    def managed(callback):
        calls.append(callback)
        return {"analysis_revision": "fixture-revision"}
    def unexpected_query(*args, **kwargs):
        pytest.fail("Snapshot persistence must not execute independent auto-commit queries")
    monkeypatch.setattr(news_repository.db, "write_transaction", managed, raising=False)
    monkeypatch.setattr(news_repository.db, "query", unexpected_query)
    article = {"article_id": "fixture-article", "title": "Synthetic test", "description": "",
        "source": "fixture", "source_type": "mock", "url": "", "published_at": None,
        "content_hash": hashlib.sha256(b"synthetic test\n").hexdigest()}
    result = news_repository.store_analysis(article, {"entities": []}, [], [])
    assert len(calls) == 1
    assert callable(calls[0])
    assert result["analysis_revision"] == "fixture-revision"


def test_database_write_transaction_delegates_callback_to_execute_write():
    transaction = object()
    events = []
    class Session:
        def __enter__(self):
            events.append("opened")
            return self
        def __exit__(self, *args): events.append("closed")
        def execute_write(self, callback):
            events.append("execute_write")
            return callback(transaction)
    class Driver:
        def session(self, **kwargs):
            assert kwargs.get("database") == "neo4j"
            return Session()
    connection = Neo4jConnection()
    connection.driver = Driver()
    assert connection.write_transaction(lambda tx: {"same_transaction": tx is transaction}) == {"same_transaction": True}
    assert events == ["opened", "execute_write", "closed"]


def test_transaction_failure_propagates_and_session_closes():
    events = []
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): events.append("closed")
        def execute_write(self, callback): return callback(object())
    class Driver:
        def session(self, **kwargs): return Session()
    connection = Neo4jConnection()
    connection.driver = Driver()
    def failing_callback(tx):
        raise RuntimeError("Synthetic transaction failure")
    with pytest.raises(RuntimeError, match="Synthetic transaction failure"):
        connection.write_transaction(failing_callback)
    assert events == ["closed"]
