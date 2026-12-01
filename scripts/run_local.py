#!/usr/bin/env python3
"""Run the existing AtmoGraph modules with an isolated local Neo4j database.

Use the repository virtual environment. Ctrl+C stops only processes launched
here. Database files and locally generated credentials remain in .runtime/.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
VERSION = "5.26.34"
ARCHIVE_SHA256 = "a7dff070b505b1df7508df50b13bf15fe523cf7e0d2e344618e88be61b01a9eb"
PORTS = {"frontend": 3000, "backend": 8010, "nlp": 8011, "bolt": 17687, "neo4j": 17474}


def prepare_database() -> tuple[Path, dict]:
    RUNTIME.mkdir(exist_ok=True)
    config_path = RUNTIME / "local-config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps({"neo4j_password": secrets.token_urlsafe(24)}))
        config_path.chmod(0o600)
    config = json.loads(config_path.read_text())
    home = RUNTIME / f"neo4j-community-{VERSION}"
    if not home.exists():
        archive = RUNTIME / f"neo4j-{VERSION}.tar.gz"
        if not archive.exists():
            cached = Path(f"/private/tmp/atmograph-neo4j-{VERSION}.tar.gz")
            if cached.exists():
                shutil.copyfile(cached, archive)
            else:
                print("Downloading Neo4j Community from official distribution…", flush=True)
                subprocess.run(["curl", "-fL", "--retry", "2", f"https://dist.neo4j.org/neo4j-community-{VERSION}-unix.tar.gz", "-o", str(archive)], check=True)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
            raise RuntimeError("Neo4j archive checksum mismatch; no archive extracted")
        with tarfile.open(archive) as package:
            package.extractall(RUNTIME, filter="data")
        (home / "conf/neo4j.conf").write_text("\n".join([
            "server.default_listen_address=127.0.0.1",
            f"server.bolt.listen_address=127.0.0.1:{PORTS['bolt']}",
            f"server.http.listen_address=127.0.0.1:{PORTS['neo4j']}",
            "server.https.enabled=false", "server.memory.heap.initial_size=128m",
            "server.memory.heap.max_size=384m", "server.memory.pagecache.size=128m",
            "dbms.usage_report.enabled=false", "",
        ]))
        subprocess.run([str(home / "bin/neo4j-admin"), "dbms", "set-initial-password", config["neo4j_password"]], check=True, stdout=subprocess.DEVNULL)
    return home, config


def wait_for(url: str, processes: list[subprocess.Popen], timeout: int = 120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError("A service exited. Inspect .runtime/*.log")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"Service readiness timed out: {url}. Inspect .runtime/*.log")


def main():
    if sys.version_info < (3, 12):
        raise SystemExit("Use Python 3.12+ for safe archive extraction.")
    for name, port in PORTS.items():
        with socket.socket() as connection:
            if connection.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Port {port} ({name}) already in use. No existing process was stopped.")
    if not shutil.which("java") or not shutil.which("npm"):
        raise SystemExit("Install Java 21 and Node.js/npm first.")
    home, config = prepare_database()
    checkpoint = ROOT / "ml/experiments/graphsage_link_prediction/checkpoint.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Supply the existing checkpoint at {checkpoint}; this launcher does not train a model.")
    if not (ROOT / "frontend/node_modules").exists():
        subprocess.run(["npm", "install", "--no-package-lock"], cwd=ROOT / "frontend", check=True)
    env = os.environ.copy()
    env.update({
        "NEO4J_URI": f"bolt://127.0.0.1:{PORTS['bolt']}", "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": config["neo4j_password"], "NEO4J_DATABASE": "neo4j",
        "NLP_BASE_URL": f"http://127.0.0.1:{PORTS['nlp']}",
        "ATMOGRAPH_BACKEND_URL": f"http://127.0.0.1:{PORTS['backend']}",
        "ATMOGRAPH_ARTICLES_STORE_PATH": str(RUNTIME / "nlp/articles.json"),
        "ATMOGRAPH_ENTITY_ANNOTATIONS_PATH": str(RUNTIME / "nlp/annotations.json"),
        "ATMOGRAPH_PROCESSED_STORE_PATH": str(RUNTIME / "nlp/processed.json"),
        "ATMOGRAPH_LOG_DIR": str(RUNTIME / "nlp/logs"),
        "PYTHONUNBUFFERED": "1",
    })
    processes, logs = [], []

    def launch(name, command, cwd, extra=None):
        log = (RUNTIME / f"{name}.log").open("a")
        logs.append(log)
        process = subprocess.Popen(command, cwd=cwd, env={**env, **(extra or {})}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        processes.append(process)
        print(f"Started {name} (PID {process.pid})", flush=True)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        launch("neo4j", [str(home / "bin/neo4j"), "console"], home)
        wait_for(f"http://127.0.0.1:{PORTS['neo4j']}", processes)
        subprocess.run([sys.executable, "backend/scripts/import_research_graph.py"], cwd=ROOT,
                       env={**env, "PYTHONPATH": str(ROOT / "backend") + os.pathsep + str(ROOT)}, check=True)
        launch("nlp", [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORTS["nlp"])], ROOT / "atmograph-nlp")
        wait_for(f"http://127.0.0.1:{PORTS['nlp']}/api/nlp/health", processes)
        launch("backend", [sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", str(PORTS["backend"])], ROOT)
        wait_for(f"http://127.0.0.1:{PORTS['backend']}/health", processes)
        launch("frontend", ["npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", str(PORTS["frontend"]), "--strictPort"], ROOT / "frontend")
        wait_for(f"http://127.0.0.1:{PORTS['frontend']}", processes)
        print(f"AtmoGraph ready: http://localhost:{PORTS['frontend']}\nBackend docs: http://127.0.0.1:{PORTS['backend']}/docs\nCtrl+C stops this stack. Logs/data remain in .runtime/.", flush=True)
        while True:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("A service stopped. Inspect .runtime/*.log")
            time.sleep(2)
    except KeyboardInterrupt:
        print("Stopping owned AtmoGraph processes…", flush=True)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
