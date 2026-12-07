#!/usr/bin/env python3
"""Unified Test Runner for AtmoGraph.

Runs test suites for:
1. Backend & Neo4j tests (Member 1 - Aiman)
2. NLP News Intelligence tests (Member 2 - Vidhi)
3. ML / GraphSAGE GNN tests (Member 3 - Yash)
4. Cross-module End-to-End integration tests

Executes each suite with proper environment isolation so the 'app' namespace
between backend and nlp do not collide.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

SUITES = [
    {
        "name": "Backend & Neo4j API (Member 1 - Aiman)",
        "command": [
            PYTHON_EXE,
            "-m",
            "pytest",
            "-o", "addopts=",
            "-q",
            "backend/tests",
        ],
        "env_extra": {
            "PYTHONPATH": os.pathsep.join(map(str, (REPO_ROOT / 'backend', REPO_ROOT / 'backend' / 'app', REPO_ROOT))),
        },
    },
    {
        "name": "NLP & News Intelligence (Member 2 - Vidhi)",
        "command": [
            PYTHON_EXE,
            "-m",
            "pytest",
            "-c",
            "atmograph-nlp/pytest.ini",
            "-o", "addopts=",
            "-q",
            "atmograph-nlp/tests",
        ],
        "env_extra": {
            "PYTHONPATH": os.pathsep.join(map(str, (REPO_ROOT / 'atmograph-nlp', REPO_ROOT))),
        },
    },
    {
        "name": "ML / GraphSAGE GNN (Member 3 - Yash)",
        "command": [
            PYTHON_EXE,
            "-m",
            "pytest",
            "-o", "addopts=",
            "-q",
            "ml/tests",
        ],
        "env_extra": {
            "PYTHONPATH": os.pathsep.join(map(str, (REPO_ROOT / 'ml', REPO_ROOT))),
        },
    },
    {
        "name": "Repository integration and command tests",
        "command": [
            PYTHON_EXE,
            "-m",
            "pytest",
            "-o", "addopts=",
            "-q",
            "tests",
        ],
        "env_extra": {
            "PYTHONPATH": os.pathsep.join(map(str, (REPO_ROOT / 'backend', REPO_ROOT / 'backend' / 'app', REPO_ROOT / 'atmograph-nlp', REPO_ROOT / 'ml', REPO_ROOT))),
        },
    },
    {"name": "Frontend component tests", "command": ["npm", "test"], "cwd": REPO_ROOT / "frontend"},
    {"name": "Frontend lint", "command": ["npm", "run", "lint"], "cwd": REPO_ROOT / "frontend"},
    {"name": "Frontend type check and production build", "command": ["npm", "run", "build"], "cwd": REPO_ROOT / "frontend"},
    {"name": "Python dependency consistency", "command": [PYTHON_EXE, "-m", "pip", "check"]},
]


def build_suites(*, live: bool = False, audit: bool = False) -> list[dict]:
    suites = [{**suite, "env_extra": dict(suite.get("env_extra", {}))} for suite in SUITES]
    if live:
        for suite in suites:
            suite["env_extra"].update({"RUN_LIVE_STACK": "1", "RUN_NEWS_CONSISTENCY_LIVE": "1", "RUN_REAL_ML_SMOKE": "1"})
    if audit:
        suites.append({"name": "Frontend dependency security audit", "command": ["npm", "audit"], "cwd": REPO_ROOT / "frontend"})
    return suites


def run_suite(suite: dict) -> bool:
    print(f"\n{'='*70}")
    print(f"RUNNING: {suite['name']}")
    print(f"{'='*70}", flush=True)

    env = os.environ.copy()
    env.update(suite.get("env_extra", {}))

    try:
        result = subprocess.run(suite["command"], cwd=suite.get("cwd", REPO_ROOT), env=env)
    except OSError as exc:
        print(f"FAILED to start {suite['name']}: {exc}", file=sys.stderr, flush=True)
        return False
    print(f"Exit code: {result.returncode}", flush=True)
    return result.returncode == 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Enable real ML smoke and local HTTP/Neo4j tests; start the local stack first")
    parser.add_argument("--audit", action="store_true", help="Also run npm audit (requires registry access)")
    args = parser.parse_args(argv)
    print(f"Starting AtmoGraph Unified Test Runner ({PYTHON_EXE})")
    print(f"Repository Root: {REPO_ROOT}")

    results = {}
    for suite in build_suites(live=args.live, audit=args.audit):
        success = run_suite(suite)
        results[suite["name"]] = success

    print(f"\n{'='*70}")
    print("FINAL TEST SUMMARY")
    print(f"{'='*70}")
    all_passed = True
    for name, success in results.items():
        status = "PASSED [OK]" if success else "FAILED [X]"
        print(f" - {name:<50} {status}")
        if not success:
            all_passed = False

    print(f"{'='*70}")
    if all_passed:
        print("All requested commands passed. Inspect skipped tests above; this result does not prove live end-to-end behavior or Git cleanliness.")
        return 0
    else:
        print("One or more test suites failed. See logs above.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

