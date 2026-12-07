"""Independent launcher/runner checks; subprocesses are explicit test doubles.

These verify command safety and test coverage wiring, not a live application.
Real services and preserved ML artifacts are checked by the opt-in suites.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"qa_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forbidden(*args, **kwargs):
    pytest.fail("Read-only preflight must not provision, install, or start services")


def test_check_success_does_not_prepare_database_or_start_services(monkeypatch, capsys):
    launcher = load_script("run_local")
    checked = []
    monkeypatch.setattr(launcher, "preflight", lambda: checked.append(True))
    monkeypatch.setattr(launcher, "prepare_database", forbidden)
    monkeypatch.setattr(launcher.subprocess, "run", forbidden)
    monkeypatch.setattr(launcher.subprocess, "Popen", forbidden)
    monkeypatch.setattr(launcher.socket, "socket", forbidden)
    assert launcher.main(["--check"]) == 0
    assert checked == [True]
    assert "preflight passed" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("message", [
    "Missing graph context: datasets/processed/graph/nodes.csv",
    "Missing Python dependency: neo4j",
    "Missing existing checkpoint; no model will be trained",
])
def test_check_failure_stops_before_runtime_mutations(monkeypatch, tmp_path, capsys, message):
    launcher = load_script("run_local")
    runtime = tmp_path / "not-created-runtime"
    monkeypatch.setattr(launcher, "RUNTIME", runtime)

    def fail_preflight():
        raise RuntimeError(message)

    monkeypatch.setattr(launcher, "preflight", fail_preflight)
    monkeypatch.setattr(launcher, "prepare_database", forbidden)
    monkeypatch.setattr(launcher.subprocess, "run", forbidden)
    monkeypatch.setattr(launcher.subprocess, "Popen", forbidden)
    monkeypatch.setattr(launcher.socket, "socket", forbidden)
    assert launcher.main(["--check"]) == 1
    output = capsys.readouterr()
    assert message in output.out + output.err
    assert not runtime.exists()


def test_preflight_runs_dependency_and_artifact_validation(monkeypatch, tmp_path):
    launcher = load_script("run_local")
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend/package-lock.json").write_text("{}")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    calls = []
    for name in ["check_tool_versions", "check_python_dependencies", "verify_artifacts"]:
        monkeypatch.setattr(launcher, name, lambda name=name: calls.append(name))
    launcher.preflight()
    assert set(calls) == {"check_tool_versions", "check_python_dependencies", "verify_artifacts"}
    assert len(calls) == 3
    assert not (tmp_path / ".runtime").exists()


def test_missing_frontend_lockfile_is_actionable_preflight_failure(monkeypatch, tmp_path):
    launcher = load_script("run_local")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    for name in ["check_tool_versions", "check_python_dependencies", "verify_artifacts"]:
        monkeypatch.setattr(launcher, name, lambda: None)
    with pytest.raises(RuntimeError, match="package-lock|lockfile"):
        launcher.preflight()


@pytest.mark.parametrize("override", ["other-existing.pt", "missing.pt", ""])
def test_checkpoint_override_cannot_bypass_trusted_bundle(monkeypatch, tmp_path, capsys, override):
    launcher = load_script("run_local")
    (tmp_path / "other-existing.pt").write_bytes(b"synthetic untrusted checkpoint")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setenv("ML_LINK_CHECKPOINT", override)
    monkeypatch.setattr(launcher, "check_tool_versions", forbidden)
    monkeypatch.setattr(launcher, "prepare_database", forbidden)
    monkeypatch.setattr(launcher.subprocess, "run", forbidden)
    assert launcher.main(["--check"]) == 1
    output = capsys.readouterr()
    assert "ML_LINK_CHECKPOINT" in output.out + output.err
    assert "trusted checkpoint" in output.out + output.err
    assert not (tmp_path / ".runtime").exists()


@pytest.mark.parametrize("absolute", [False, True])
def test_same_trusted_checkpoint_override_is_allowed(monkeypatch, tmp_path, absolute):
    launcher = load_script("run_local")
    expected = Path("ml/experiments/graphsage_link_prediction/checkpoint.pt")
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend/package-lock.json").write_text("{}")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setenv("ML_LINK_CHECKPOINT", str(tmp_path / expected) if absolute else str(expected))
    for name in ["check_tool_versions", "check_python_dependencies", "verify_artifacts"]:
        monkeypatch.setattr(launcher, name, lambda: None)
    assert launcher.preflight() is None


def test_child_environment_binds_verified_checkpoint_and_local_proxy(monkeypatch, tmp_path):
    launcher = load_script("run_local")
    (tmp_path / "frontend/node_modules").mkdir(parents=True)
    runtime = tmp_path / ".runtime"
    runtime.mkdir()
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "RUNTIME", runtime)
    monkeypatch.setattr(launcher, "preflight", lambda: None)
    monkeypatch.setenv("ML_LINK_CHECKPOINT", "untrusted-parent-override.pt")
    monkeypatch.setenv("VITE_API_BASE_URL", "https://external.example.invalid")
    monkeypatch.setattr(launcher, "PORTS", {"frontend": 3000, "backend": 8010, "nlp": 8011, "bolt": 17687, "neo4j": 17474})
    monkeypatch.setattr(launcher, "prepare_database", lambda: (tmp_path / "neo4j", {"neo4j_password": "synthetic-only"}))
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)

    class ClosedPort:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def connect_ex(self, address):
            return 1

    monkeypatch.setattr(launcher.socket, "socket", ClosedPort)
    monkeypatch.setattr(launcher, "wait_for", lambda *args, **kwargs: None)
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0))
    observed = []

    def start(command, **kwargs):
        observed.append((command, kwargs["env"]))
        if command[0] == "npm":
            raise KeyboardInterrupt
        return SimpleNamespace(pid=12345, poll=lambda: 0, wait=lambda **kwargs: 0)

    monkeypatch.setattr(launcher.subprocess, "Popen", start)
    assert launcher.main([]) == 0
    assert len(observed) == 4
    assert any("--app-dir" in command and "backend" in command for command, _ in observed)
    for _, env in observed:
        assert env["ML_LINK_CHECKPOINT"] == str(tmp_path / "ml/experiments/graphsage_link_prediction/checkpoint.pt")
        assert env["VITE_API_BASE_URL"] == ""


def test_existing_frontend_tree_is_checked_before_database_provision(monkeypatch, tmp_path):
    launcher = load_script("run_local")
    (tmp_path / "frontend/node_modules").mkdir(parents=True)
    (tmp_path / "frontend/package-lock.json").write_text("{}")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "PORTS", {})
    for name in ["check_tool_versions", "check_python_dependencies", "verify_artifacts"]:
        monkeypatch.setattr(launcher, name, lambda: None)
    calls = []

    def checked(command, **kwargs):
        assert command == ["npm", "ls", "--depth=0"]
        assert Path(kwargs["cwd"]) == tmp_path / "frontend"
        calls.append("validated frontend")
        return "Synthetic valid dependency tree"

    def provision():
        calls.append("database provisioning")
        raise RuntimeError("synthetic stop before database provisioning")

    monkeypatch.setattr(launcher, "checked_command", checked)
    monkeypatch.setattr(launcher, "prepare_database", provision)
    monkeypatch.setattr(launcher.subprocess, "run", forbidden)
    with pytest.raises(RuntimeError, match="synthetic stop"):
        launcher.main([])
    assert calls == ["validated frontend", "database provisioning"]


def test_invalid_existing_frontend_tree_fails_check_without_provision(monkeypatch, tmp_path, capsys):
    launcher = load_script("run_local")
    (tmp_path / "frontend/node_modules").mkdir(parents=True)
    (tmp_path / "frontend/package-lock.json").write_text("{}")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "RUNTIME", tmp_path / ".runtime")
    for name in ["check_tool_versions", "check_python_dependencies", "verify_artifacts"]:
        monkeypatch.setattr(launcher, name, lambda: None)
    calls = []

    def invalid(command, **kwargs):
        calls.append(command)
        raise RuntimeError("npm ls reports missing eslint")

    monkeypatch.setattr(launcher, "checked_command", invalid)
    monkeypatch.setattr(launcher, "prepare_database", forbidden)
    monkeypatch.setattr(launcher.subprocess, "run", forbidden)
    monkeypatch.setattr(launcher.subprocess, "Popen", forbidden)
    assert launcher.main(["--check"]) == 1
    assert calls == [["npm", "ls", "--depth=0"]]
    output = capsys.readouterr()
    assert "npm --prefix frontend ci" in output.out + output.err
    assert "missing eslint" in output.out + output.err
    assert not launcher.RUNTIME.exists()


@pytest.mark.parametrize("version,accepted", [
    ((18, 20, 0), False), ((20, 18, 3), False), ((20, 19, 0), True),
    ((20, 20, 0), True), ((21, 7, 0), False), ((22, 12, 0), False),
    ((22, 13, 0), True), ((23, 11, 0), False), ((24, 0, 0), True),
    ((26, 7, 0), True),
])
def test_supported_node_boundaries(monkeypatch, version, accepted):
    launcher = load_script("run_local")
    monkeypatch.setattr(launcher.shutil, "which", lambda tool: f"/synthetic/{tool}")

    def checked(command, **kwargs):
        if command[0] == "java":
            return 'openjdk version "21.0.1"'
        if command[0] == "node":
            return "v" + ".".join(map(str, version))
        return "11.0.0"

    monkeypatch.setattr(launcher, "checked_command", checked)
    if accepted:
        assert launcher.check_tool_versions() is None
    else:
        with pytest.raises(RuntimeError, match="Node.js"):
            launcher.check_tool_versions()


def test_artifact_preflight_uses_real_verifier_command_and_reports_failure(monkeypatch):
    launcher = load_script("run_local")
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="Missing required graph context")

    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="graph context|artifact|Artifact"):
        launcher.verify_artifacts()
    assert len(calls) == 1
    assert calls[0][0][1:] == ["-m", "ml.inference.artifacts", "verify"]
    assert Path(calls[0][1]["cwd"]) == ROOT


def test_dependency_checks_isolate_conflicting_app_namespaces_and_logs(monkeypatch):
    launcher = load_script("run_local")
    calls = []
    loaded_models = []

    def checked(command, **kwargs):
        calls.append((command, kwargs))
        if Path(kwargs["cwd"]) == ROOT / "atmograph-nlp":
            fake_app = ModuleType("app")
            fake_app.__path__ = []
            fake_main = ModuleType("app.main")
            fake_main.app = object()
            fake_config = ModuleType("app.config")
            fake_config.get_settings = lambda: SimpleNamespace(spacy_model="configured-test-model")
            fake_spacy = ModuleType("spacy")
            fake_spacy.load = loaded_models.append
            with monkeypatch.context() as isolated:
                for name, value in {"app": fake_app, "app.main": fake_main, "app.config": fake_config,
                                    "spacy": fake_spacy, "uvicorn": ModuleType("uvicorn")}.items():
                    isolated.setitem(sys.modules, name, value)
                exec(command[2], {})
        return "imports passed"

    monkeypatch.setattr(launcher, "checked_command", checked)
    launcher.check_python_dependencies()
    assert len(calls) == 2
    assert [Path(kwargs["cwd"]) for _, kwargs in calls] == [ROOT / "backend", ROOT / "atmograph-nlp"]
    for command, kwargs in calls:
        assert command[1] == "-c"
        assert "from app.main import app" in command[2]
        assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
        for key in ["ATMOGRAPH_LOG_DIR", "ATMOGRAPH_ARTICLES_STORE_PATH", "ATMOGRAPH_ENTITY_ANNOTATIONS_PATH"]:
            assert not Path(kwargs["env"][key]).is_relative_to(ROOT)
    assert loaded_models == ["configured-test-model"]


def test_dependency_import_failure_provides_install_instruction(monkeypatch):
    launcher = load_script("run_local")

    def missing(*args, **kwargs):
        raise RuntimeError("ModuleNotFoundError: No module named 'neo4j'")

    monkeypatch.setattr(launcher, "checked_command", missing)
    with pytest.raises(RuntimeError, match="pip install.*backend/requirements.txt"):
        launcher.check_python_dependencies()


def test_missing_node_modules_uses_lockfile_ci_without_bypass(monkeypatch, tmp_path):
    launcher = load_script("run_local")
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend/package-lock.json").write_text("{}")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "RUNTIME", tmp_path / ".runtime")
    monkeypatch.setattr(launcher, "preflight", lambda: None)
    monkeypatch.setattr(launcher, "PORTS", {})
    monkeypatch.setattr(launcher, "prepare_database", lambda: (tmp_path / "neo4j", {"neo4j_password": "synthetic-only"}))
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    # Stop before any service starts. The launcher must already have installed
    # from its lockfile, using npm ci, rather than a mutable install command.
    def stop_service(*args, **kwargs):
        raise RuntimeError("synthetic stop before service startup")

    monkeypatch.setattr(launcher.subprocess, "Popen", stop_service)
    try:
        launcher.main([])
    except (RuntimeError, FileNotFoundError, KeyError):
        pass
    npm = [(command, kwargs) for command, kwargs in calls if command[0] == "npm"]
    assert len(npm) == 1
    assert npm[0][0] == ["npm", "ci"]
    assert Path(npm[0][1]["cwd"]) == tmp_path / "frontend"


def command_set(suites):
    return {tuple(suite["command"]) for suite in suites}


def test_runner_default_checks_all_python_directories_and_frontend(monkeypatch):
    runner = load_script("run_all_tests")
    observed = []
    monkeypatch.setattr(runner, "run_suite", lambda suite: observed.append(suite) or True)
    assert runner.main([]) == 0
    commands = command_set(observed)
    for directory in ["ml/tests", "backend/tests", "tests", "atmograph-nlp/tests"]:
        assert any(directory in command and "pytest" in command for command in commands), directory
    for command in [("npm", "test"), ("npm", "run", "lint"), ("npm", "run", "build")]:
        assert command in commands
    assert any(command[1:] == ("-m", "pip", "check") for command in commands)


def test_runner_nlp_has_own_config_and_frontend_own_directory(monkeypatch):
    runner = load_script("run_all_tests")
    observed = []
    monkeypatch.setattr(runner, "run_suite", lambda suite: observed.append(suite) or True)
    assert runner.main([]) == 0
    nlp = next(suite for suite in observed if "atmograph-nlp/tests" in suite["command"])
    config = nlp["command"].index("-c")
    assert nlp["command"][config + 1] == "atmograph-nlp/pytest.ini"
    paths = nlp["env_extra"]["PYTHONPATH"].split(__import__("os").pathsep)
    assert Path(paths[0]) == ROOT / "atmograph-nlp"
    for suite in observed:
        if suite["command"][0] == "npm":
            assert Path(suite["cwd"]) == ROOT / "frontend"


def test_runner_live_explicitly_enables_all_opt_in_suites(monkeypatch):
    runner = load_script("run_all_tests")
    observed = []
    monkeypatch.setattr(runner, "run_suite", lambda suite: observed.append(suite) or True)
    assert runner.main(["--live"]) == 0
    python_suites = [suite for suite in observed if "pytest" in suite["command"]]
    assert python_suites
    for suite in python_suites:
        for flag in ["RUN_REAL_ML_SMOKE", "RUN_LIVE_STACK", "RUN_NEWS_CONSISTENCY_LIVE"]:
            assert suite["env_extra"][flag] == "1"


def test_runner_audit_flag_adds_frontend_dependency_scan(monkeypatch):
    runner = load_script("run_all_tests")
    observed = []
    monkeypatch.setattr(runner, "run_suite", lambda suite: observed.append(suite) or True)
    assert runner.main(["--audit"]) == 0
    assert ("npm", "audit") in command_set(observed)


def test_runner_failure_is_nonzero_and_never_claims_clean_repository(monkeypatch, capsys):
    runner = load_script("run_all_tests")
    monkeypatch.setattr(runner, "run_suite", lambda suite: False)
    assert runner.main([]) == 1
    output = capsys.readouterr().out.lower()
    assert "repository is clean and integrated" not in output
    assert "failed" in output


def test_run_suite_preserves_command_failure_and_environment(monkeypatch):
    runner = load_script("run_all_tests")
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(runner.subprocess, "run", run)
    suite = {"name": "Synthetic command failure", "command": ["npm", "test"],
             "cwd": ROOT / "frontend", "env_extra": {"QA_MARKER": "synthetic"}}
    assert runner.run_suite(suite) is False
    assert calls[0][0] == ["npm", "test"]
    assert Path(calls[0][1]["cwd"]) == ROOT / "frontend"
    assert calls[0][1]["env"]["QA_MARKER"] == "synthetic"
