# 基于多模态大模型的桌面 GUI 智能体

输入一条任务指令后，程序截取当前画面，用 OCR 找到文字和位置，再让本机 Ollama 中的 Qwen3-VL 选择要操作的控件。程序执行点击后，重新检查画面、应用状态和事件顺序。演示在独立的 Edge 测试页面上运行，项目也提供 Windows 原生桌面入口。

- [结项报告（PDF）](Document/Week8/Week8_项目结项报告.pdf)
- [系统演示（MP4）](Document/Week8/Week8_系统演示视频.mp4)
- [演示、回放与计时](Document/Week8/README.md)
- [原生输入与多步任务补测](Document/Week8/supplement/README.md)

## 从源码开始

演示在 Windows 11 和 Python 3.12 上验收。准备 Node.js 20 或更高版本、Microsoft Edge、Tesseract 5 和 Ollama。Python 包本身支持 3.11 至 3.13。

下面的命令会克隆当前交付分支。也可以在分支页面选择 **Code → Download ZIP**，解压后从 `python --version` 开始。

```powershell
git clone --branch codex/week8-gap-closure --single-branch --depth 1 https://github.com/ZhanboGong777/multimodal-desktop-gui-agent.git
Set-Location multimodal-desktop-gui-agent
python --version
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install -r requirements.txt
& $projectPython -m pip install -e .
npm.cmd install --prefix ./.demo-deps playwright@1.62.1
$playwrightModule = (Resolve-Path ./.demo-deps/node_modules/playwright).Path
```

如果 `python` 指向了其他版本，可以用 `py -3.12 -m venv .venv` 建环境。Node 不在 `PATH` 时，可在演示命令中加 `--node` 并传入 `node.exe` 的路径。Edge 装在非默认位置时，在 PowerShell 设置 `WEEK7_EDGE_EXECUTABLE`。

安装 Tesseract 后，复制仓库带的英中语言文件。

```powershell
$ocrData = 'C:/gui-agent-tessdata'
New-Item -ItemType Directory -Path $ocrData -Force | Out-Null
Copy-Item 'Document/Week6/resources/tesseract/*.traineddata' $ocrData
```

打开 `configs/week6_role_models.yaml`。把 `perception.ocr` 下的 `tesseract_tessdata_dir` 改成 `C:/gui-agent-tessdata`，再检查 `tesseract_library_path` 是否指向本机的 DLL。常见位置是 `C:/Program Files/Tesseract-OCR/libtesseract-5.dll`。

启动 Ollama 后，可用 `ollama pull qwen3-vl:8b-instruct` 下载演示模型。服务地址为 `http://127.0.0.1:11434`。预检会核对评测用模型的摘要 `70e58e37beb15464e19aa903dedb2cba828b89c0fb186f75ff2738c7347b96eb`。若同名模型的摘要不符，复跑评测需准备该固定版本。

## 跑一次演示

```powershell
& $projectPython scripts/week8_demo.py --preflight --playwright $playwrightModule
& $projectPython scripts/week8_demo.py --smoke --playwright $playwrightModule
& $projectPython scripts/week8_demo.py --playwright $playwrightModule
```

第一条检查环境。第二条用 Edge 截图，检查 OCR 能否读到 `Board overview` 和 `Focus view`。这一步需要通过模型预检，实际只截屏和识字。第三条打开演示面板，选「把看板切到专注视图」，再点「开始演示」。界面会显示模型选中的控件、点击前后的画面和应用事件。运行记录在 `outputs/week8-demo/`。

展品、行程和保存案例的回放见[演示说明](Document/Week8/README.md)。

## 原生桌面与各周实验

先用下列命令检查 Week 6 的工作流示例。`--validate-only` 只检查工作流文件或指令参数，适合安装后先确认命令能用。

```powershell
& $projectPython scripts/week6_agent_cli.py --workflow configs/week6_example_workflow.json --validate-only
```

原生桌面 CLI 默认模拟执行，仍可截图并调用模型。加 `--execute` 后才会实际输入，并在终端逐个计划确认。查看运行状态的命令在[第 6 周使用说明](Document/Week6/README.md#状态与证据)中。

| 周次 | 文档 |
| --- | --- |
| 1 | [技术调研](Document/Week1/Week1_GUI_Agent_Technical_Research.md) · [双端环境](Document/Week1/Week1_Development_Environment_and_Dual_Device_Workflow.md) |
| 2 | [截图、OCR 与鼠键控制实验](Document/Week2/Week2_Experiment_Report.md) |
| 3 | [公开数据与任务规划](Document/Week3/Week3_Experiment_Report.md) |
| 4 | [运行说明](Document/Week4/Week4_Usage.md) · [基础任务测试](Document/Week4/Week4_Basic_Task_Test_Report.md) |
| 5 | [LoRA 训练与评估](Document/Week5/README.md) · [C11 适配器](artifacts/week5/c11/README.md) |
| 6 | [原生任务、状态监看和 OCR](Document/Week6/README.md) · [实验报告 PDF](Document/Week6/Week6_实验报告.pdf) |
| 7 | [任务定义、正式评测和复测](Document/Week7/README.md) · [实验报告 PDF](Document/Week7/Week7_实验报告.pdf) |

## 测试与目录

在 Windows 11、Python 3.12 和 UTF-8 环境中，3,857 项测试通过，Ruff 也通过。全量回归需要 PyTorch，可按[官方安装说明](https://pytorch.org/get-started/locally/)选用与机器匹配的版本。

```powershell
& $projectPython -m pip install -r requirements-dev.txt -r requirements-agent.txt
$env:PYTHONUTF8 = '1'
& $projectPython -m pytest -q
& $projectPython -m ruff check .
```

`src/gui_agent/` 放主模块，`scripts/` 放运行和实验入口，`configs/` 放配置，`tests/` 放自动化测试。`Document/` 收录报告、说明和实验用的小型素材，`artifacts/week5/c11/` 存放 C11 LoRA 适配器。

## 常见问题

| 现象 | 检查位置 |
| --- | --- |
| 找不到 Node 或 Playwright | 用 `--preflight` 看路径，必要时传 `--node` 或 `--playwright` |
| OCR 语言文件缺失 | 检查 `tesseract_tessdata_dir` 下的 `eng.traineddata` 和 `chi_sim.traineddata` |
| 找不到模型或摘要不符 | 确认 Ollama 已运行，先看 `ollama list`，再看预检输出 |
| 面板打开了，任务结果未通过 | 查看 `outputs/week8-demo/` 中的最后一张图、动作回执和事件顺序 |

项目代码使用 [MIT 许可证](LICENSE)。OCR 语言资源另附[上游许可证](Document/Week6/resources/tesseract/LICENSE)。
