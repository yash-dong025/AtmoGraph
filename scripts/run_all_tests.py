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
            "-q",
            "backend/tests",
        ],
        "env_extra": {
            "PYTHONPATH": f"{REPO_ROOT / 'backend'}:{REPO_ROOT / 'backend' / 'app'}:{REPO_ROOT}",
        },
    },
    {
        "name": "NLP & News Intelligence (Member 2 - Vidhi)",
        "command": [
            PYTHON_EXE,
            "-m",
            "pytest",
            "-q",
            "atmograph-nlp/tests",
        ],
        "env_extra": {
            "PYTHONPATH": f"{REPO_ROOT / 'atmograph-nlp'}:{REPO_ROOT}",
        },
    },
    {
        "name": "ML / GraphSAGE GNN (Member 3 - Yash)",
        "command": [
            PYTHON_EXE,
            "-m",
            "pytest",
            "-q",
            "ml/tests",
        ],
        "env_extra": {
            "PYTHONPATH": f"{REPO_ROOT / 'ml'}:{REPO_ROOT}",
        },
    },
    {
        "name": "Cross-Module End-to-End Integration",
        "command": [
            PYTHON_EXE,
            "-m",
            "pytest",
            "-q",
            "tests/test_end_to_end_integration.py",
        ],
        "env_extra": {
            "PYTHONPATH": f"{REPO_ROOT / 'backend'}:{REPO_ROOT / 'backend' / 'app'}:{REPO_ROOT / 'atmograph-nlp'}:{REPO_ROOT / 'ml'}:{REPO_ROOT}",
        },
    },
]


def run_suite(suite: dict) -> bool:
    print(f"\n{'='*70}")
    print(f"RUNNING: {suite['name']}")
    print(f"{'='*70}")

    env = os.environ.copy()
    env.update(suite.get("env_extra", {}))

    result = subprocess.run(
        suite["command"],
        cwd=REPO_ROOT,
        env=env,
    )
    return result.returncode == 0


def main():
    print(f"Starting AtmoGraph Unified Test Runner ({PYTHON_EXE})")
    print(f"Repository Root: {REPO_ROOT}")

    results = {}
    for suite in SUITES:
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
        print("All test suites passed successfully! Repository is clean and integrated.")
        sys.exit(0)
    else:
        print("One or more test suites failed. See logs above.")
        sys.exit(1)


if __name__ == "__main__":
    main()

