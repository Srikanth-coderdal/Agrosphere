"""Offline deployment checks; no production indexes or model downloads."""
import asyncio
import runpy
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import dotenv
import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

import config
import main
from services import extension_db


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deployment_files_have_expected_static_configuration():
    dockerfile = (REPO_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    start_script = (REPO_ROOT / "backend" / "start.sh").read_text(encoding="utf-8")

    assert "download.pytorch.org/whl/cpu" in dockerfile
    assert any(line.strip().startswith("USER ") for line in dockerfile.splitlines())
    assert "COPY backend/data/pdfs/" in dockerfile
    assert "HEALTHCHECK" in dockerfile

    for excluded in (".env", "*.db", "*.bak", "*.pkl", "consented_uploads"):
        assert excluded in dockerignore

    assert '${PORT:-8000}' in start_script

    copy_lines = [line for line in dockerfile.splitlines() if line.strip().startswith("COPY ")]
    assert not any(
        any(forbidden in line.lower() for forbidden in (".env", ".db", "ml/", "tests/"))
        for line in copy_lines
    )


def test_cpu_torch_install_precedes_requirements_install():
    dockerfile = (REPO_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    lines = dockerfile.splitlines()
    cpu_install = next(
        index for index, line in enumerate(lines)
        if "torch==2.14.0" in line and "download.pytorch.org/whl/cpu" in line
    )
    requirements_install = next(
        index for index, line in enumerate(lines)
        if "pip install" in line and "-r requirements.txt" in line
    )

    assert cpu_install < requirements_install


def test_chroma_directory_is_created_before_appuser_chown():
    dockerfile = (REPO_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    lines = dockerfile.splitlines()
    mkdir_line = next(index for index, line in enumerate(lines) if "mkdir -p" in line)
    chown_line = next(index for index, line in enumerate(lines) if "chown -R appuser:appuser /app" in line)

    assert ".chroma" in lines[mkdir_line]
    assert mkdir_line < chown_line


def test_deploy_build_and_run_image_names_match():
    deploy = (REPO_ROOT / "DEPLOY.md").read_text(encoding="utf-8")
    build_line = next(line for line in deploy.splitlines() if "docker build -f backend/Dockerfile" in line)
    build_image = build_line.split("-t", 1)[1].strip().split()[0]
    run_block = next(block for block in deploy.split("```") if "docker run --name" in block)
    run_image = run_block.strip().splitlines()[-1].strip().rstrip("\\")

    assert build_image == run_image


@pytest.fixture
def startup_fixture(tmp_path):
    shell = shutil.which("sh")
    if not shell:
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        shell = str(git_bash) if git_bash.is_file() else None
    if not shell:
        pytest.skip("A POSIX shell is required for entrypoint tests")
    source = Path(__file__).resolve().parents[1] / "backend" / "start.sh"
    (tmp_path / "start.sh").write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "bin").mkdir()
    fake_python = tmp_path / "bin" / "python"
    fake_python.write_text(
        '#!/bin/sh\n'
        'printf "%s\\n" "$*" >> calls.log\n'
        'if [ "$1" = "ingest_pdfs.py" ]; then\n'
        '  if [ -f fail-ingestion ]; then exit 7; fi\n'
        '  mkdir -p .chroma\n'
        '  : > data/bm25_index.pkl\n'
        'fi\n', encoding="utf-8", newline="\n",
    )
    fake_python.chmod(0o755)
    return tmp_path, shell


@pytest.mark.parametrize("chroma_exists,bm25_exists", [(False, False), (True, False), (False, True), (True, True)])
def test_startup_only_ingests_when_an_index_is_missing(startup_fixture, chroma_exists, bm25_exists):
    directory, shell = startup_fixture
    if chroma_exists:
        (directory / ".chroma").mkdir()
    if bm25_exists:
        (directory / "data" / "bm25_index.pkl").touch()
    result = subprocess.run(
        [shell, "-c", 'PATH="$PWD/bin:$PATH" sh ./start.sh'],
        cwd=directory, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    calls = (directory / "calls.log").read_text().splitlines()
    expected = [] if chroma_exists and bm25_exists else ["ingest_pdfs.py"]
    assert calls == expected + ["-m uvicorn main:app --host 0.0.0.0 --port 8000"]


def test_startup_does_not_serve_after_ingestion_failure(startup_fixture):
    directory, shell = startup_fixture
    (directory / "fail-ingestion").touch()
    result = subprocess.run(
        [shell, "-c", 'PATH="$PWD/bin:$PATH" sh ./start.sh'],
        cwd=directory, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 7
    assert (directory / "calls.log").read_text().splitlines() == ["ingest_pdfs.py"]


@pytest.mark.parametrize("value, expected", [
    (None, ["http://localhost:3000"]),
    (" https://one.example , https://two.example, ", ["https://one.example", "https://two.example"]),
    ("", []),
])
def test_origins_are_loaded_from_environment(monkeypatch, value, expected):
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    if value is None:
        monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    else:
        monkeypatch.setenv("ALLOWED_ORIGINS", value)
    loaded = runpy.run_path(config.__file__)
    assert loaded["settings"].ALLOWED_ORIGINS == expected


@pytest.mark.parametrize("value", ["*", "https://one.example,*", "https://*.example"])
def test_wildcard_origins_are_rejected(value):
    with pytest.raises(ValueError, match="never wildcards"):
        config.parse_allowed_origins(value)


def test_cors_only_accepts_configured_origins():
    # Use the real app's configured CORS middleware with deterministic origins.
    middleware = next(item for item in main.app.user_middleware if item.cls is CORSMiddleware)
    assert middleware.kwargs["allow_origins"] == config.settings.ALLOWED_ORIGINS
    probe = FastAPI()
    options = {**middleware.kwargs, "allow_origins": config.parse_allowed_origins("https://one.example,https://two.example")}
    probe.add_middleware(CORSMiddleware, **options)
    client = TestClient(probe)
    for origin in ["https://one.example", "https://two.example"]:
        response = client.options("/", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
    response = client.options("/", headers={"Origin": "https://untrusted.example", "Access-Control-Request-Method": "POST"})
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_readiness_before_startup_is_unavailable(monkeypatch):
    monkeypatch.delattr(main.app.state, "retrieval_ready", raising=False)
    response = TestClient(main.app).get("/api/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}


def test_lifespan_transitions_to_ready_after_both_resources_load(monkeypatch):
    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def delayed_load(function):
            started.set()
            await release.wait()
            function()
            finished.set()

        calls = []
        monkeypatch.setattr(main.asyncio, "to_thread", delayed_load)
        monkeypatch.setattr(main, "load_retrieval_resources", lambda: calls.append("loaded"))
        monkeypatch.setattr(main, "get_local_classifier", lambda: SimpleNamespace(is_ready=lambda: False))
        async with main.lifespan(main.app):
            await asyncio.wait_for(started.wait(), timeout=2)
            assert (await main.readiness_check()).status_code == 503
            release.set()
            await asyncio.wait_for(finished.wait(), timeout=2)
            assert calls == ["loaded"]
            assert (await main.readiness_check()).status_code == 200
            assert TestClient(main.app).get("/api/ready").json() == {"status": "ready"}
            # Health contract remains unchanged even with no local classifier.
            health = TestClient(main.app).get("/api/health")
            assert health.status_code == 200
            assert set(health.json()) == {"status", "gemini_api_key_configured", "onnx_classifier_ready"}
            assert health.json()["status"] == "healthy"
        assert (await main.readiness_check()).status_code == 503

    asyncio.run(scenario())


def test_failed_warmup_remains_unavailable(monkeypatch):
    def fail():
        raise RuntimeError("Synthetic model load failure")

    monkeypatch.setattr(main.app.state, "retrieval_ready", False, raising=False)
    monkeypatch.setattr(main, "load_retrieval_resources", fail)
    asyncio.run(main.warm_retrieval(main.app))
    assert TestClient(main.app).get("/api/ready").status_code == 503


def test_shutdown_cancels_pending_warmup(monkeypatch):
    async def scenario():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def blocked_load(function):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(main.asyncio, "to_thread", blocked_load)
        monkeypatch.setattr(main, "get_local_classifier", lambda: SimpleNamespace(is_ready=lambda: False))
        async with main.lifespan(main.app):
            await asyncio.wait_for(started.wait(), timeout=2)
        assert cancelled.is_set()
        assert (await main.readiness_check()).status_code == 503

    asyncio.run(scenario())


def test_resource_loader_checks_nonempty_vector_store_before_reranker(monkeypatch):
    calls = []
    monkeypatch.setattr(extension_db, "get_chroma_collection", lambda: SimpleNamespace(count=lambda: 0))
    monkeypatch.setattr(extension_db, "_get_reranker", lambda: calls.append("reranker"))
    with pytest.raises(RuntimeError, match="Vector store is empty"):
        extension_db.load_retrieval_resources()
    assert calls == []
    monkeypatch.setattr(extension_db, "get_chroma_collection", lambda: SimpleNamespace(count=lambda: 1))
    extension_db.load_retrieval_resources()
    assert calls == ["reranker"]


def test_resource_loader_propagates_reranker_failure(monkeypatch):
    monkeypatch.setattr(extension_db, "get_chroma_collection", lambda: SimpleNamespace(count=lambda: 1))

    def fail():
        raise RuntimeError("Synthetic reranker failure")

    monkeypatch.setattr(extension_db, "_get_reranker", fail)
    with pytest.raises(RuntimeError, match="Synthetic reranker failure"):
        extension_db.load_retrieval_resources()
