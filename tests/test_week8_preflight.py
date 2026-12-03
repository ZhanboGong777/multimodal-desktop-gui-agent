"""Readiness failures identify the missing local prerequisite early."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def preflight(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("week8_preflight")


@pytest.mark.parametrize(
    ("models", "success", "detail"),
    [
        ([{"name": "expected", "digest": "abc"}], True, "匹配"),
        ([], False, "缺少"),
        ([{"name": "expected", "digest": "other"}], False, "摘要"),
    ],
)
def test_local_catalog_distinguishes_digest_and_missing_model(
    preflight, monkeypatch, models, success, detail
):
    class Connection:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 11434 and timeout > 0

        def request(self, method, path):
            assert (method, path) == ("GET", "/api/tags")

        def getresponse(self):
            return SimpleNamespace(
                status=200, read=lambda _: json.dumps({"models": models}).encode()
            )

        def close(self):
            pass

    monkeypatch.setattr(preflight, "HTTPConnection", Connection)
    benchmark = SimpleNamespace(
        ENDPOINT="http://127.0.0.1:11434", MODEL="expected", MODEL_DIGEST="abc"
    )
    ok, message = preflight.ollama_check(benchmark)
    assert ok is success and detail in message


def test_missing_explicit_node_is_not_replaced(preflight, tmp_path):
    candidate = tmp_path / "missing-node.exe"
    bundle = tmp_path / "bundle"
    (bundle / "bin").mkdir(parents=True)
    (bundle / "bin/node.exe").touch()
    node, detail = preflight.node_check(candidate, [bundle])
    assert node is None and str(candidate) in detail


def test_remote_endpoint_is_rejected_before_connection(preflight):
    passed, detail = preflight.ollama_check(
        SimpleNamespace(ENDPOINT="http://example.invalid:11434")
    )
    assert not passed and "本机" in detail
