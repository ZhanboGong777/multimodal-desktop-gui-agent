"""Discover and check the local prerequisites for the Week 8 demonstration."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
EDGE_DEFAULT = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
CHECK_TIMEOUT = 3
MAX_OLLAMA_CATALOG_BYTES = 1024 * 1024

# Requiring the installed module checks its dependencies without launching a browser.
PROBE_PLAYWRIGHT = """
const path = require('node:path');
const candidates = JSON.parse(process.argv[1]);
if (process.argv[2] === 'discover') {
  try {
    candidates.unshift(path.dirname(require.resolve('playwright/package.json')));
  } catch {}
}
for (const directory of new Set(candidates)) {
  try {
    const { chromium } = require(directory);
    if (!chromium || typeof chromium.launch !== 'function') continue;
    const version = require(path.join(directory, 'package.json')).version;
    console.log(JSON.stringify({ directory, version }));
    process.exit(0);
  } catch {}
}
process.exitCode = 1;
"""


def child_result(command):
    try:
        return subprocess.run(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CHECK_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def bundled_node_roots():
    cache = Path.home() / ".cache/codex-runtimes"
    roots = [cache / "codex-primary-runtime/dependencies/node"]
    if cache.is_dir():
        roots.extend(sorted(cache.glob("*/dependencies/node")))
    return roots


def node_check(explicit, bundles):
    if explicit is not None:
        candidates = [explicit]
    else:
        on_path = shutil.which("node")
        candidates = ([Path(on_path)] if on_path else []) + [
            Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "nodejs/node.exe",
            *(root / part for root in bundles for part in ("bin/node.exe", "bin/node")),
        ]
    node = next(
        (path.expanduser().resolve() for path in candidates if path.expanduser().is_file()), None
    )
    if node is None and explicit is not None:
        return None, f"找不到指定的 Node.js 可执行文件：{explicit}"
    if node is None:
        return None, "找不到 Node.js。请安装后加入 PATH，或用 --node 指定可执行文件。"
    reply = child_result([str(node), "--version"])
    if reply is None or reply.returncode or not reply.stdout.strip().startswith("v"):
        return None, f"Node.js 无法运行或探测超时：{node}"
    return node, f"Node.js {reply.stdout.strip()} · {node}"


def npm_global_root(node):
    # Invoke npm's JavaScript entry point directly, without Windows .cmd or a shell.
    candidates = (
        node.parent / "node_modules/npm/bin/npm-cli.js",
        node.parent.parent / "node_modules/npm/bin/npm-cli.js",
        node.parent.parent / "lib/node_modules/npm/bin/npm-cli.js",
    )
    npm = next((path for path in candidates if path.is_file()), None)
    if npm is None:
        return None
    reply = child_result(
        [str(node), str(npm), "root", "--global", "--offline", "--no-update-notifier"]
    )
    if reply is not None and reply.returncode == 0:
        directory = Path(reply.stdout.strip())
        if directory.is_absolute() and directory.is_dir():
            return directory
    return None


def playwright_check(node, explicit, bundles):
    if node is None:
        return None, "需要可运行的 Node.js 才能加载 Playwright。"
    if explicit is not None:
        roots = [explicit]
    else:
        roots = [
            ROOT / "node_modules/playwright",
            node.parent / "node_modules/playwright",
            node.parent.parent / "node_modules/playwright",
            node.parent.parent / "lib/node_modules/playwright",
            *(root / "node_modules/playwright" for root in bundles),
        ]
        if appdata := os.environ.get("APPDATA"):
            roots.append(Path(appdata) / "npm/node_modules/playwright")
    candidates = [str(path.expanduser().resolve()) for path in roots if path.expanduser().is_dir()]
    mode = "explicit" if explicit is not None else "discover"

    def probe(paths):
        return child_result([str(node), "-e", PROBE_PLAYWRIGHT, json.dumps(paths), mode])

    reply = probe(candidates)
    if (
        explicit is None
        and reply is not None
        and reply.returncode
        and (global_root := npm_global_root(node))
    ):
        installed = global_root / "playwright"
        if installed.is_dir() and str(installed.resolve()) not in candidates:
            reply = probe([str(installed.resolve())])
    if reply is not None and reply.returncode == 0:
        try:
            found = json.loads(reply.stdout)
            path = Path(found["directory"]).resolve()
            if path.is_dir():
                return path, f"Playwright {found['version']} · {path}"
        except (KeyError, TypeError, ValueError):
            pass
    if explicit is not None:
        return None, f"无法加载指定的 Playwright 模块：{explicit}"
    return None, "找不到可加载的 Playwright 模块。请安装，或用 --playwright 指定模块目录。"


def edge_check():
    path = Path(os.environ.get("WEEK7_EDGE_EXECUTABLE") or EDGE_DEFAULT)
    if not path.is_absolute():
        return False, "WEEK7_EDGE_EXECUTABLE 必须是 Edge 可执行文件的绝对路径。"
    if not path.is_file():
        return False, f"找不到 Edge：{path}。可用 WEEK7_EDGE_EXECUTABLE 指定安装路径。"
    return True, f"Microsoft Edge · {path}"


def tesseract_check(benchmark):
    from yaml import YAMLError

    try:
        from gui_agent.perception.ocr import to_tesseract_languages
        from gui_agent.perception.tesseract_api import PersistentTesseract

        config = benchmark.load_config(benchmark.CONFIG).perception.ocr
        library = config.tesseract_library_path
        directory = config.tesseract_tessdata_dir
        if config.engine != "tesseract" or config.tesseract_transport != "persistent":
            return False, "演示评测配置需要使用 Tesseract 持久 OCR。"
        if library is None or not library.is_file():
            return False, f"找不到评测配置中的 Tesseract DLL：{library}"
        languages = to_tesseract_languages(config.languages)
        if directory is None or not directory.is_dir():
            return False, f"找不到评测配置中的 Tesseract 语言目录：{directory}"
        missing = [
            path.name
            for path in (directory / f"{name}.traineddata" for name in languages)
            if not path.is_file() or not path.stat().st_size
        ]
        if missing:
            return False, f"{directory} 缺少可用语言文件：{', '.join(missing)}"
        engine = PersistentTesseract(library)
        engine.close()
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError, YAMLError) as error:
        return (
            False,
            f"无法读取评测 OCR 配置或载入 Tesseract DLL（{type(error).__name__}）：{error}",
        )
    return True, f"Tesseract DLL 可载入 · 已找到 {', '.join(languages)} 语言文件"


def ollama_check(benchmark):
    endpoint = urlsplit(benchmark.ENDPOINT)
    if endpoint.scheme != "http" or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return False, "模型探测只允许连接本机 Ollama。"
    try:
        with closing(
            HTTPConnection(endpoint.hostname, endpoint.port, timeout=CHECK_TIMEOUT)
        ) as connection:
            connection.request("GET", "/api/tags")
            response = connection.getresponse()
            if response.status != 200:
                return False, f"Ollama 模型清单返回 HTTP {response.status}。"
            content = response.read(MAX_OLLAMA_CATALOG_BYTES + 1)
    except (OSError, HTTPException):
        return False, f"无法连接本机 Ollama（{benchmark.ENDPOINT}）。请确认服务已运行。"
    try:
        if len(content) > MAX_OLLAMA_CATALOG_BYTES:
            raise ValueError
        models = json.loads(content)["models"]
        if not isinstance(models, list):
            raise TypeError
    except (KeyError, TypeError, ValueError):
        return False, "本机 Ollama 返回的模型清单无法识别。"
    model = next(
        (item for item in models if isinstance(item, dict) and item.get("name") == benchmark.MODEL),
        None,
    )
    if model is None:
        return False, f"本机 Ollama 缺少演示所需模型 {benchmark.MODEL}。"
    if model.get("digest") != benchmark.MODEL_DIGEST:
        return False, f"{benchmark.MODEL} 已安装，但摘要与评测固定版本不符。"
    return True, f"{benchmark.MODEL} 已安装，摘要与评测版本匹配。"


def preflight(node: Path | None = None, playwright: Path | None = None) -> dict:
    """Report local demo readiness without opening Edge or asking Ollama for inference."""
    checks = []

    def add(identifier, ok, detail):
        checks.append({"id": identifier, "ok": ok, "detail": detail})

    try:
        prefix = "." if __package__ else ""
        module = import_module(prefix + "week7_benchmark", __package__)
        import_module(prefix + "week7_retest_ocr", __package__)
        import_module(prefix + "week7_retest_semantic", __package__)
        # The SDK and the OCR adapter are otherwise imported at the first request and frame.
        import_module("openai")
        import_module("pytesseract")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        module = None
        add("python", False, f"当前 Python 无法导入评测依赖：{error}")
    else:
        add("python", True, f"Python {platform.python_version()} · 评测依赖可导入")

    bundles = bundled_node_roots()
    node_path, detail = node_check(node, bundles)
    add("node", node_path is not None, detail)
    playwright_path, detail = playwright_check(node_path, playwright, bundles)
    add("playwright", playwright_path is not None, detail)
    add("edge", *edge_check())
    if module is None:
        add("tesseract", False, "需要先修复 Python 依赖，再检查评测 OCR 配置。")
        add("ollama", False, "需要先修复 Python 依赖，再核对评测固定模型。")
    else:
        add("tesseract", *tesseract_check(module))
        add("ollama", *ollama_check(module))
    return {
        "ok": all(check["ok"] for check in checks),
        "checks": checks,
        "node": str(node_path) if node_path is not None else None,
        "playwright": str(playwright_path) if playwright_path is not None else None,
    }
