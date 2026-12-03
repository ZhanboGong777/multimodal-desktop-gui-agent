"""Exercise the production Edge capture and OCR path before an on-site demo."""

from __future__ import annotations

import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import week7_benchmark as benchmark
from PIL import Image
from week7_retest_ocr import enhanced_screen_ocr

from gui_agent.runtime.observation import ObservationError
from gui_agent.runtime.schemas import TaskSpec
from gui_agent.runtime.verification import Verifier

VIEWPORT = (1024, 768)
MARKERS = ["Board overview", "Focus view"]
SMOKE_ERRORS = (KeyError, OSError, RuntimeError, TypeError, ValueError, subprocess.TimeoutExpired)


def run_smoke(out: Path, node: Path, playwright: Path, *, headed=False) -> dict:
    directory = out.resolve() / f"smoke_{datetime.now(UTC):%Y%m%d_%H%M%SZ}_{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    checks = []
    report = {
        "schema": "week8.smoke.v1",
        "mode": "headed" if headed else "headless",
        "evidence_directory": str(directory),
        "browser": None,
        "frame": None,
        "checks": checks,
        "model_inference_requests": 0,
        "input_actions": 0,
    }
    started = time.perf_counter()

    def record(check_id, ok, detail):
        checks.append({"id": check_id, "ok": ok, "detail": detail})

    bridge = None
    with (directory / "browser.stderr.log").open("xb") as stderr:
        try:
            bridge = benchmark.Bridge(node, playwright, stderr, headed=headed)
            browser = bridge.call(
                "start", width=VIEWPORT[0], height=VIEWPORT[1], app="board", variant="overview"
            )
            report["browser"] = browser
            if (browser["width"], browser["height"], browser["dpr"], browser["headless"]) != (
                *VIEWPORT,
                1,
                not headed,
            ):
                raise ValueError("窗口尺寸、DPR 或可见模式不一致。")
            version = browser["version"]
            if not isinstance(version, str) or not version:
                raise ValueError("缺少 Edge 版本回执。")
            before = bridge.call("snapshot")
            if (
                before["app"] != "board"
                or before["variant"] != "overview"
                or before["state"]["view"] != "board"
                or before["events"] != []
            ):
                raise ValueError("初始看板状态或事件清单不符合预期。")
        except SMOKE_ERRORS as exc:
            record("edge_fixture", False, f"隔离 Edge 或本地看板无法启动：{exc}")
        else:
            record("edge_fixture", True, f"Edge {version} · 1024×768 · DPR 1")
            try:
                config = benchmark.load_config(benchmark.CONFIG)
                viewport = benchmark.Viewport(bridge, "board-01", *VIEWPORT)
                with enhanced_screen_ocr():
                    capture = viewport.observer(config, directory).observe()
                path = Path(capture.image_path).resolve()
                if not path.is_relative_to(directory):
                    raise ValueError("截图不在本次测试的证据目录。")
                with Image.open(path) as image:
                    if image.format != "PNG" or image.size != VIEWPORT:
                        raise ValueError("截图格式或尺寸不符合要求。")
                    image.verify()
                if bridge.call("snapshot") != before:
                    raise ValueError("截图前后看板状态或事件发生变化。")
                verification = Verifier().check_task(
                    TaskSpec(
                        case_id="week8_smoke",
                        instruction="Read the initial board.",
                        expect_text=MARKERS,
                    ),
                    capture,
                )
                report["frame"] = {
                    "file": path.name,
                    "sha256": benchmark.sha(path),
                    "size": list(VIEWPORT),
                    "ocr_engine": capture.ocr_engine,
                    "ocr_errors": capture.errors,
                    "expected_text": MARKERS,
                    "verification": verification.model_dump(mode="json"),
                }
                passed = (
                    capture.ocr_engine.split("+", 1)[0] == "tesseract"
                    and not capture.errors
                    and verification.passed
                )
                record(
                    "capture_ocr",
                    passed,
                    "已从实际截图识别 Board overview 和 Focus view。"
                    if passed
                    else f"OCR 未通过：{verification.detail}；引擎 {capture.ocr_engine}。",
                )
            except ObservationError as exc:
                record("capture_ocr", False, f"截图或读取画面失败：{exc}")
            except SMOKE_ERRORS as exc:
                record("capture_ocr", False, f"截图或 OCR 核验失败：{exc}")
        finally:
            if bridge is not None:
                try:
                    exit_code = bridge.close()
                except SMOKE_ERRORS as exc:
                    record("browser_close", False, f"无法确认浏览器桥接正常退出：{exc}")
                else:
                    record("browser_close", exit_code == 0, f"浏览器桥接退出码 {exit_code}。")

    report["ok"] = len(checks) == 3 and all(item["ok"] for item in checks)
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    benchmark.dump(directory / "report.json", report)
    return report
