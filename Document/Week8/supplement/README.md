# 结项补测说明

本次补测沿用 [Week 8 交付基线](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/tree/32ccea659268a54e80023d6a487d5e66aa8e7dc7)，日期为 2026 年 12 月 10 日。原周报、Week 7 的 40 次正式评测和结项提交继续按原版本引用。

## Windows 与 Linux 输入

Windows 补测使用 2560 × 1600 显示器和 DPI 为 144 的独立测试窗。测试窗收到了点击、ASCII 键入、拖拽及向下滚动。修复前，PyAutoGUI 0.9.54 的 Windows 滚轮调用未在指定位置送出预期输入。修复后，向下两格在测试窗中记为 −240 单位。最后用 Alt+F4 关闭测试窗，并从原进程句柄读到退出码 0。[修复前回执](evidence/windows_before_wheel_fix.json) · [修复后回执](evidence/windows.json)

Debian 容器在 1024 × 768 和 1600 × 900 的 X11 虚拟显示器上完成了截图、OCR 和同一组键鼠操作。1600 × 900 的试验先让宿主机 Ollama 根据截图选择按钮，Linux 项目执行器点击后，窗口显示 `MARKED OK`。其余键鼠步骤由测试脚本给出。[1024 × 768 回执](evidence/linux_x11_1024.json) · [1600 × 900 回执](evidence/linux_x11_model_1600.json) · [点击前](evidence/linux_x11_model_1600_before.png) · [点击后](evidence/linux_x11_model_1600_after_mark.png)

## 浏览器任务

在 1600 × 900 的 Edge 测试页中，两个任务各跑一次。脚本给定阶段条件，模型按每个阶段的新画面选控件。两次都核对了最终文字、页面状态、事件次序和输入记录，均未触发重试。

| 任务 | 用时（秒） | 模型请求 | 实际点击 |
| --- | ---: | ---: | ---: |
| [把展品加入候选](evidence/catalogue-03_after.png) | 58.229 | 2 | 2 |
| [保存行程](evidence/travel-05_after.png) | 117.995 | 4 | 4 |

1024 × 768 的看板任务另跑两轮。开始前模型未驻留的一轮用时 55.355 秒，客户端模型调用耗时 48.140 秒。已驻留的一轮为 35.103 秒和 25.500 秒。两次均通过，一次请求、一次点击。驻留状态以运行前的 Ollama `api/ps` 为准，系统文件缓存沿用当时状态，后台负载未做对照。[逐项运行记录](evidence/staged_runs.jsonl) · [浏览器核对记录](evidence/browser_checks.json)

第 1 周的[阅读补记](Week1_工程阅读补记.md)列出四篇补读的工程文章，也补记了第 2 周找回的 Windows 截图和 OCR 日志。

## 复验入口

Windows 可在仓库根目录启动下列脚本。脚本会打开测试窗，输入前核对窗口和坐标。在未锁屏的桌面运行，中途保持测试窗在前台。此脚本用 `tesseract.exe` 做 OCR，须能从 `PATH` 找到该程序，且 `tesseract --list-langs` 包含 `eng`。输出目录须为新目录。

```powershell
tesseract --list-langs
& $projectPython scripts/week8_native_input_supplement.py --execute --out ./outputs/windows-native-recheck
```

在仓库根目录执行以下命令可复验 Linux 输入。容器内的启动脚本会等待 Xvfb 和 Openbox 就绪，源码只读挂载，结果写到 `outputs/week8-x11`。每次复跑应换一个新的 `--out` 目录名。

```powershell
docker build -t week8-native-evidence Document/Week8/supplement
$repoPath = (Get-Location).Path
$evidencePath = (New-Item -ItemType Directory -Force ./outputs/week8-x11).FullName
docker run --rm --init --network none -e WEEK8_X11_SIZE=1024x768x24 `
  --mount "type=bind,source=$repoPath,target=/repo,readonly" `
  --mount "type=bind,source=$evidencePath,target=/evidence" `
  week8-native-evidence timeout 100 sh Document/Week8/supplement/run_linux_x11.sh `
  --out /evidence/linux-native-recheck
```

若要复验一次模型选控件，先启动容器可访问的宿主 Ollama，并准备根目录 README 指定的模型。把显示尺寸设为 `1600x900x24`，删去 `--network none`，换一个新输出目录并追加 `--model-endpoint http://host.docker.internal:11434/v1`。脚本也接受回环地址的本机 Ollama `/v1` 端点。

浏览器复测沿用现有参数。先按[交付 README](../../../README.md#从源码开始)配置 Python、Node、Playwright、OCR 和本地模型。试验结束后，按任务查看动作回执、最后一张截图和应用事件，确认是否通过。

以下命令从 `PATH` 定位 Node.js。若刚安装 Node.js 或未将它加入 `PATH`，可以把 `$node` 直接设为 `node.exe` 的绝对路径。

```powershell
$node = Get-Command node -CommandType Application -ErrorAction Stop | Select-Object -First 1 -ExpandProperty Source
& $projectPython scripts/week8_profile.py --out ./outputs/board-residency-recheck --node $node --playwright $playwrightModule
& $projectPython scripts/week7_benchmark.py --out ./outputs/staged-large-recheck --node $node --playwright $playwrightModule --width 1600 --task-id catalogue-03 --task-id travel-05 --retest-candidate --staged-recovery
```

Windows 滚轮一格对应 120 个单位。修复在有指定位置时先移动指针，再按格数派发事件。按派发时间核对，测试窗收到 −240 单位，与向下两格的请求一致。回归同时检查 Windows 的定位和当前位置两种调用，以及其他系统的原调用参数。[微软 Win32 滚轮文档](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-mouse_event)

Windows 11 / Python 3.12 的 UTF-8 环境中，全量回归 3,857 项通过，相关定向回归 241 项通过，Ruff 通过。[复验记录](evidence/checks.json)。交付复核另重跑 282 项相关测试，确认 Linux 照此页的 Docker 命令可复现。[交付复核记录](evidence/review_pass2.json)

## 测试范围

Windows 输入用一块物理屏幕，Linux 输入用 X11 容器。Wayland、混合 DPI 和多屏还需单独验证。第 1 周缺原设备的 MPS 日志，第 5 周机器挂起期间没有资源采样。展品、行程结果只覆盖本页的两个受控任务，整体结果以[第 7 周正式评测](../../Week7/README.md)为准。
