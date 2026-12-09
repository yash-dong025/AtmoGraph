#!/usr/bin/env python3
"""Run the existing AtmoGraph modules with an isolated local Neo4j database.

Use the repository virtual environment. Ctrl+C stops only processes launched
here. Database files and locally generated credentials remain in .runtime/.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
VERSION = "5.26.34"
ARCHIVE_SHA256 = "a7dff070b505b1df7508df50b13bf15fe523cf7e0d2e344618e88be61b01a9eb"
PORTS = {"frontend": 3000, "backend": 8010, "nlp": 8011, "bolt": 17687, "neo4j": 17474}


def checked_command(command: list[str], *, label: str, cwd: Path = ROOT, env: dict | None = None) -> str:
    """Run a read-only prerequisite probe and retain useful installation errors."""
    try:
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"{label} could not run: {exc}") from exc
    if result.returncode:
        output = (result.stderr or result.stdout or "No diagnostic output").strip()
        raise RuntimeError(f"{label} failed (exit {result.returncode}):\n{output}")
    return result.stdout + result.stderr


def check_tool_versions() -> None:
    if sys.version_info < (3, 12):
        raise RuntimeError("Use Python 3.12+ for safe archive extraction. Create the virtual environment with that interpreter.")
    if not shutil.which("java"):
        raise RuntimeError("Install Java 21 and put its java executable on PATH before starting Neo4j.")
    java_version = checked_command(["java", "-version"], label="Java version check")
    match = re.search(r'(?:openjdk|java)\s+(?:version\s+)?"?(\d+)', java_version, re.IGNORECASE)
    if not match or int(match.group(1)) != 21:
        raise RuntimeError("Neo4j requires Java 21. Select Java 21 using JAVA_HOME/PATH and retry.")
    if not shutil.which("node") or not shutil.which("npm"):
        raise RuntimeError("Install Node.js 20.19+, 22.13+, or 24+ with npm before starting the frontend.")
    node_version = checked_command(["node", "--version"], label="Node.js version check").strip()
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", node_version)
    if not match:
        raise RuntimeError(f"Cannot parse Node.js version {node_version!r}; use Node.js 20.19+, 22.13+, or 24+.")
    major, minor, _ = map(int, match.groups())
    if not ((major == 20 and minor >= 19) or (major == 22 and minor >= 13) or major >= 24):
        raise RuntimeError("Frontend tools require Node.js 20.19+, 22.13+, or 24+; other older/odd release lines are unsupported.")
    checked_command(["npm", "--version"], label="npm availability check")


def check_python_dependencies() -> None:
    install = (
        f"Install dependencies with {sys.executable} -m pip install -r backend/requirements.txt "
        "-r ml/requirements-test.txt -r atmograph-nlp/requirements.txt -r ml/requirements-inference-tested.txt; "
        f"then {sys.executable} -m spacy download en_core_web_sm."
    )
    # Import the real applications in separate processes because both use app.*.
    # NLP configures logging at import; redirect all local paths into a temporary
    # directory so --check never creates runtime state or article stores.
    with tempfile.TemporaryDirectory(prefix="atmograph-preflight-") as temporary:
        temporary_path = Path(temporary)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
               "ATMOGRAPH_LOG_DIR": str(temporary_path / "logs"),
               "ATMOGRAPH_ARTICLES_STORE_PATH": str(temporary_path / "articles.json"),
               "ATMOGRAPH_ENTITY_ANNOTATIONS_PATH": str(temporary_path / "annotations.json"),
               "ATMOGRAPH_PROCESSED_STORE_PATH": str(temporary_path / "processed.json")}
        for name, module_root, imports in (
            ("Backend/inference", ROOT / "backend",
             "import uvicorn, torch, torch_geometric, numpy, pandas, scipy, sklearn, pyarrow; from app.main import app"),
            ("NLP/en_core_web_sm", ROOT / "atmograph-nlp",
             "import uvicorn, spacy; from app.main import app; from app.config import get_settings; spacy.load(get_settings().spacy_model)"),
        ):
            try:
                checked_command([sys.executable, "-c", imports], label=f"{name} import check", cwd=module_root,
                                env={**env, "PYTHONPATH": os.pathsep.join((str(module_root), str(ROOT)))})
            except RuntimeError as exc:
                raise RuntimeError(f"{exc}\n{install}") from exc


def verify_artifacts() -> None:
    try:
        checked_command([sys.executable, "-m", "ml.inference.artifacts", "verify"], label="Trusted inference artifact verification",
                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    except RuntimeError as exc:
        raise RuntimeError(f"{exc}\nRestore the existing trusted manifest and approved local artifacts described in ml/artifacts/README.md. "
                           "Do not rebuild the manifest to bypass verification or retrain the model.") from exc


def preflight() -> None:
    """Check prerequisites without provisioning or depending on unused ports."""
    # The isolated launcher verifies and serves one reviewed inference bundle.
    # Custom checkpoints remain available through standalone backend startup.
    expected_checkpoint = ROOT / "ml/experiments/graphsage_link_prediction/checkpoint.pt"
    override = os.environ.get("ML_LINK_CHECKPOINT")
    if override is not None:
        configured = Path(override).expanduser()
        if not configured.is_absolute():
            configured = ROOT / configured
        if not override or configured.resolve() != expected_checkpoint.resolve():
            raise RuntimeError("Unset ML_LINK_CHECKPOINT for the isolated launcher; it must serve the trusted checkpoint verified by the manifest. Use standalone backend startup for a reviewed custom checkpoint.")
    check_tool_versions()
    if not (ROOT / "frontend/package-lock.json").is_file():
        raise RuntimeError("Missing frontend/package-lock.json. Restore the reviewed lockfile before running npm ci.")
    check_python_dependencies()
    verify_artifacts()
    if not (ROOT / "frontend/node_modules").is_dir():
        print("Frontend dependencies are absent. Normal launch will run npm ci; --check does not install packages.", flush=True)
    else:
        try:
            checked_command(["npm", "ls", "--depth=0"], label="Frontend dependency check", cwd=ROOT / "frontend")
        except RuntimeError as exc:
            raise RuntimeError(f"{exc}\nRun npm --prefix frontend ci to restore the reviewed dependency tree.") from exc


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate prerequisites and trusted artifacts without provisioning or starting services")
    args = parser.parse_args(argv)
    try:
        preflight()
    except RuntimeError as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 1
    if args.check:
        print("Preflight passed. No services started or runtime database state created.", flush=True)
        return 0
    for name, port in PORTS.items():
        with socket.socket() as connection:
            if connection.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Port {port} ({name}) already in use. No existing process was stopped.")
    if not (ROOT / "frontend/node_modules").exists():
        subprocess.run(["npm", "ci"], cwd=ROOT / "frontend", check=True)
    home, config = prepare_database()
    env = os.environ.copy()
    env.update({
        "NEO4J_URI": f"bolt://127.0.0.1:{PORTS['bolt']}", "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": config["neo4j_password"], "NEO4J_DATABASE": "neo4j",
        "NLP_BASE_URL": f"http://127.0.0.1:{PORTS['nlp']}",
        "ATMOGRAPH_BACKEND_URL": f"http://127.0.0.1:{PORTS['backend']}",
        "ML_LINK_CHECKPOINT": str(ROOT / "ml/experiments/graphsage_link_prediction/checkpoint.pt"),
        "VITE_API_BASE_URL": "",
        "ATMOGRAPH_ARTICLES_STORE_PATH": str(RUNTIME / "nlp/articles.json"),
        "ATMOGRAPH_ENTITY_ANNOTATIONS_PATH": str(RUNTIME / "nlp/annotations.json"),
        "ATMOGRAPH_PROCESSED_STORE_PATH": str(RUNTIME / "nlp/processed.json"),
        "ATMOGRAPH_LOG_DIR": str(RUNTIME / "nlp/logs"),
        "PYTHONUNBUFFERED": "1",
        "LIVE_MONITOR_ENABLED": os.environ.get("LIVE_MONITOR_ENABLED", "true"),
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
        # Stop dependants first. Backend lifespan joins its monitor before
        # Neo4j/NLP stop, allowing an in-flight source transaction to finish.
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=600 if len(processes) > 2 and process is processes[2] else 15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=15)
        for log in logs:
            log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
