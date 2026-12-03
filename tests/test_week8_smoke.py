"""Run the Week 8 smoke checks without launching a browser or calling the model."""

from __future__ import annotations

import importlib
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from gui_agent.runtime.schemas import ElementRef, ObservationSnapshot
from gui_agent.schemas import BoundingBox, Point, ScreenInfo


@pytest.fixture
def smoke(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("week8_smoke")


def fake_run(
    smoke,
    monkeypatch,
    tmp_path,
    *,
    headed=False,
    viewport_width=1024,
    labels=("Board overview", "Focus view"),
    close_exit=0,
    corrupt_frame=False,
):
    calls = []
    out = tmp_path / "evidence"
    node = tmp_path / "bin/node.exe"
    node.parent.mkdir()
    node.touch()
    playwright = tmp_path / "node_modules/playwright"
    playwright.mkdir(parents=True)
    config = object()
    width, height = 1024, 768
    browser = {
        "width": viewport_width,
        "height": height,
        "dpr": 1,
        "headless": not headed,
        "version": "test-browser",
    }

    class Bridge:
        def __init__(self, node_path, playwright_path, _stderr, *, headed):
            assert (node_path, playwright_path) == (node, playwright)
            self.headless = not headed
            assert self.headless == browser["headless"]

        def call(self, op, **fields):
            calls.append(op)
            if op == "start":
                assert fields == {
                    "width": width,
                    "height": height,
                    "app": "board",
                    "variant": "overview",
                }
                return browser
            assert op == "snapshot", f"unexpected smoke bridge operation: {op}"
            return {
                "app": "board",
                "variant": "overview",
                "state": {"view": "board", "stage": "overview"},
                "events": [],
            }

        def close(self):
            calls.append("close")
            return close_exit

    class Viewport:
        def __init__(self, bridge, task_id, w, h):
            assert isinstance(bridge, Bridge)
            assert (task_id, w, h) == ("board-01", width, height)

        def observer(self, selected_config, directory):
            assert selected_config is config

            def observe():
                calls.append("observe")
                directory.mkdir(parents=True, exist_ok=True)
                frame = directory / "week7_frame_0001.png"
                Image.new("RGB", (width, height)).save(frame)
                if corrupt_frame:
                    data = frame.read_bytes()
                    frame.write_bytes(data[: len(data) // 2])
                return ObservationSnapshot(
                    observation_id="obs-0001",
                    captured_at=datetime(2026, 1, 1, tzinfo=UTC),
                    image_path=str(frame),
                    screen_info=ScreenInfo(
                        screenshot_width=width,
                        screenshot_height=height,
                        control_width=width,
                        control_height=height,
                    ),
                    elements=[
                        ElementRef(
                            element_id=f"obs-0001-e{index:03d}",
                            text=label,
                            bounding_box=BoundingBox(left=1, top=1, right=10, bottom=10),
                            center=Point(x=5, y=5),
                            confidence=0.95,
                        )
                        for index, label in enumerate(labels)
                    ],
                    ocr_engine="tesseract",
                    window_title="Week 7 benchmark application",
                    window_class="isolated-playwright-page",
                    window_id="week7-fixture:board-01:1024x768",
                    foreground_stable=True,
                )

            return SimpleNamespace(observe=observe, foreground_matches=lambda _: True)

    def load_config(path):
        assert path == smoke.benchmark.CONFIG
        return config

    monkeypatch.setattr(smoke.benchmark, "Bridge", Bridge)
    monkeypatch.setattr(smoke.benchmark, "Viewport", Viewport)
    monkeypatch.setattr(smoke.benchmark, "load_config", load_config)
    monkeypatch.setattr(smoke, "enhanced_screen_ocr", nullcontext)
    report = smoke.run_smoke(out, node, playwright, headed=headed)
    return report, calls


def check_statuses(report):
    return {item["id"]: item["ok"] for item in report["checks"]}


@pytest.mark.parametrize("headed", [False, True])
def test_smoke_verifies_real_png_and_expected_ocr_without_actions(
    smoke, monkeypatch, tmp_path, headed
):
    report, calls = fake_run(smoke, monkeypatch, tmp_path, headed=headed)
    assert report["ok"] is True
    assert check_statuses(report) == {
        "edge_fixture": True,
        "capture_ocr": True,
        "browser_close": True,
    }
    assert report["browser"]["headless"] is not headed
    assert isinstance(report["frame"], dict)
    assert Path(report["evidence_directory"]).is_dir()
    assert calls == ["start", "snapshot", "observe", "snapshot", "close"]


@pytest.mark.parametrize(
    "settings",
    [{"labels": ("Board overview",)}, {"corrupt_frame": True}],
    ids=["missing-ocr-label", "corrupt-frame"],
)
def test_invalid_frame_or_ocr_cannot_pass_and_still_closes(smoke, monkeypatch, tmp_path, settings):
    report, calls = fake_run(smoke, monkeypatch, tmp_path, **settings)
    assert report["ok"] is False
    assert check_statuses(report) == {
        "edge_fixture": True,
        "capture_ocr": False,
        "browser_close": True,
    }
    assert calls.count("observe") == 1
    assert calls[-1] == "close"


def test_viewport_mismatch_skips_capture_and_closes(smoke, monkeypatch, tmp_path):
    report, calls = fake_run(smoke, monkeypatch, tmp_path, viewport_width=800)
    assert report["ok"] is False
    assert check_statuses(report)["edge_fixture"] is False
    assert check_statuses(report)["browser_close"] is True
    assert report["frame"] is None
    assert "observe" not in calls
    assert calls[-1] == "close"


def test_nonzero_bridge_close_prevents_success(smoke, monkeypatch, tmp_path):
    report, calls = fake_run(smoke, monkeypatch, tmp_path, close_exit=7)
    assert report["ok"] is False
    assert check_statuses(report) == {
        "edge_fixture": True,
        "capture_ocr": True,
        "browser_close": False,
    }
    assert calls[-1] == "close"
