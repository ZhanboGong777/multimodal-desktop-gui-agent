# 基于多模态大模型的桌面 GUI 智能体

系统从屏幕截图识别控件，调用视觉模型生成操作，经项目执行器派发鼠标或键盘输入，再读取新画面并校验目标状态。这是 Week 8 交付分支，包含源码、测试、配置、演示面板和复现说明。

## 交付材料

- [Week 8 结项报告（PDF）](Document/Week8/Week8_项目结项报告.pdf)
- [Week 8 系统演示（下载 MP4）](Document/Week8/Week8_系统演示视频.mp4)
- [Week 8 演示和复现说明](Document/Week8/README.md)
- [结项补测说明](Document/Week8/supplement/README.md)
- [Week 6 实验报告（PDF）](Document/Week6/Week6_实验报告.pdf)
- [Week 7 实验报告（PDF）](Document/Week7/Week7_实验报告.pdf)

## 从源码开始

第八周演示在 Windows 11 / Python 3.12 上验收。项目 Python 包支持 3.11–3.13。演示还需要本机 Node.js、Playwright、Microsoft Edge、Tesseract 5 和 Ollama。Windows 原生窗口输入与隔离 Edge 演示使用不同的执行后端。

可以在本分支的 **Code → Download ZIP** 下载源码，也可以在 PowerShell 执行以下命令。

```powershell
git clone --branch codex/week8-submission --single-branch --depth 1 https://github.com/ZhanboGong777/multimodal-desktop-gui-agent.git
Set-Location multimodal-desktop-gui-agent
```

在仓库根目录确认当前 `python` 指向 Python 3.12，再创建虚拟环境。如果电脑装了 Windows Python 启动器，也可用 `py -3.12 -m venv .venv`。

```powershell
python --version
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install -r requirements.txt
& $projectPython -m pip install -e .
npm.cmd install --prefix ./.demo-deps playwright@1.62.1
$playwrightModule = (Resolve-Path ./.demo-deps/node_modules/playwright).Path
```

如果使用已安装的 Playwright，可在下列命令中传入 `--playwright <模块目录>`。Node 不在 `PATH` 时，用 `--node <node.exe 的路径>`。项目直接调用已安装的 Edge。自定义安装路径时可在本次终端设置 `WEEK7_EDGE_EXECUTABLE`。

安装 Tesseract 5 后，将仓库提供的两份语言文件复制到下方目录。编辑 `configs/week6_role_models.yaml` 中 `perception.ocr` 下的两个字段。把 `tesseract_tessdata_dir` 改为 `C:/gui-agent-tessdata`，并确认 `tesseract_library_path` 指向本机的 C API DLL，常见路径为 `C:/Program Files/Tesseract-OCR/libtesseract-5.dll`。

```powershell
$ocrData = 'C:/gui-agent-tessdata'
New-Item -ItemType Directory -Path $ocrData -Force | Out-Null
Copy-Item 'Document/Week6/resources/tesseract/*.traineddata' $ocrData
```

打开本机 Ollama，服务默认地址为 `http://127.0.0.1:11434`。服务启动后可用 `ollama pull qwen3-vl:8b-instruct` 安装模型。演示预检会核对 `qwen3-vl:8b-instruct` 的完整摘要 `70e58e37beb15464e19aa903dedb2cba828b89c0fb186f75ff2738c7347b96eb`。若同名模型的摘要不同，请用评测时的版本复现。安装和配置问题均可通过预检查看。

## 演示与复现

```powershell
& $projectPython scripts/week8_demo.py --preflight --playwright $playwrightModule
& $projectPython scripts/week8_demo.py --smoke --playwright $playwrightModule
& $projectPython scripts/week8_demo.py --playwright $playwrightModule
```

1. `--preflight` 检查依赖和模型摘要。`--smoke` 用真实 Edge 截图和 OCR 核对看板上的 `Board overview` 与 `Focus view`，期间没有规划请求和输入。
2. 在面板选「把看板切到专注视图」并开始。模型从屏幕选中 `Focus view`，项目执行器在隔离页面内点击。看终态文字、应用状态和事件顺序三项核对结果。可勾选「同时打开 Edge」查看独立窗口。
3. 多步可选「把琥珀花瓶加入候选名单」或「保存 Harbor Walk 行程」。预设阶段给出每一步待验证的状态。模型按新截图选择控件，程序在严格条件下有限重试。

运行记录默认写到 `outputs/week8-demo/`。保存的案例可用 `--replay` 打开，参数是面板支持的 1024 × 768 单任务案例目录，例如 `catalogue-03_1024x768_a01`。上一级目录须保留 `receipt.json` 和 `runs.jsonl`。面板会标记「已保存回放」。演示程序仅与本机的独立测试页面交互，不控制用户正在使用的浏览器页面。原生桌面 CLI 的行为与确认步骤见后文。

```powershell
& $projectPython scripts/week8_profile.py --out ./outputs/board-repeat --playwright $playwrightModule
```

计时脚本在相同视口串行执行两次看板任务，每次使用新浏览器上下文。输出包括实际请求、动作、耗时、三项验收及运行前观察到的模型驻留状态。它不会卸载 Ollama 模型，故两次都驻留时只能作为同配置重复测量。`--out` 需指定空闲的新路径。

[详细演示与回放说明](Document/Week8/README.md)

## 原生桌面与实验

```powershell
& $projectPython scripts/week6_agent_cli.py --workflow configs/week6_example_workflow.json --validate-only
& $projectPython -S scripts/week6_status.py --run-dir "outputs/week6/<run-id>" --watch --interval 1
```

将示例中的 `<run-id>` 替换为本次运行目录。`--validate-only` 只校验工作流或指令参数，不加载模型配置、不截图或发送输入。普通桌面 CLI 默认 dry-run，仍可能观察屏幕并调用配置的模型。`--execute` 会实际输入，需要用户在交互终端确认。建议先在专用测试窗口练习。脚本将未知输入和已确认动作分别记录，避免把结果未知的动作自动重发。

- [第 1 周安装与双端配置](Document/Week1/Week1_Development_Environment_and_Dual_Device_Workflow.md)
- [第 2 周感知实验](Document/Week2/Week2_Experiment_Report.md)
- [第 3 周数据与规划实验](Document/Week3/Week3_Experiment_Report.md)
- [第 4 周运行说明](Document/Week4/Week4_Usage.md)与[基础任务测试报告](Document/Week4/Week4_Basic_Task_Test_Report.md)。
- [第 5 周训练复现](Document/Week5/Reproduction.md) 与 [C11 适配器说明](artifacts/week5/c11/README.md)。适配器依赖另行准备的 Qwen2.5-VL-3B 基座和实验数据，与 Ollama 演示使用的模型分开。
- [第 6 周原生任务、状态监看和 OCR](Document/Week6/README.md)
- [第 7 周评测及复测](Document/Week7/README.md)。20 个任务，两种视口，按截图、应用状态和事件顺序联合评分；第八周演示样本不改写这批历史记录。

## 检查与目录

本分支在 Windows 11 / Python 3.12 的 UTF-8 环境中通过了全部 3,857 项测试，Ruff 检查通过（`3857 tests, ruff clean`）。全量回归需要 PyTorch，安装方式见 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)。

```powershell
& $projectPython -m pip install -r requirements-dev.txt -r requirements-agent.txt
$env:PYTHONUTF8 = '1'
& $projectPython -m pytest -q
& $projectPython -m ruff check .
```

| 路径 | 用途 |
| --- | --- |
| `src/gui_agent/` | 截图感知、数据处理、模型客户端、规划、输入及校验 |
| `scripts/` | Windows/macOS 原型、训练、评估、演示和状态检查入口 |
| `configs/` | 模型、感知和工作流配置 |
| `tests/` | 自动化测试及必要的小型夹具 |
| `Document/` | 周报、说明、演示任务、复现夹具和 OCR 语言文件 |
| `artifacts/week5/c11/` | 提交过的 LoRA 适配器、配置和摘要 |

本分支保留运行、验证和阅读报告所需的文件。运行记录默认写到 `outputs/`。历史逐案记录可从 [Week 6 使用说明](Document/Week6/README.md)和 [Week 7 评测说明](Document/Week7/README.md)中的历史链接查看。

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 找不到 Node 或 Playwright | 用 `--preflight` 查看路径；显式传 `--node` 或 `--playwright` |
| Tesseract DLL 可以加载，语言文件缺失 | 检查 YAML 下的 `tesseract_tessdata_dir` 和 `eng.traineddata`、`chi_sim.traineddata` |
| 模型未装、连不上或摘要不符 | 确认本机 Ollama 正常运行，通过 `ollama list` 查看名称，再看预检的摘要提示 |
| 页面打开但任务未通过 | 查看面板显示的屏幕、应用状态、事件顺序和动作回执。长等待与终态未通过分别判断 |
| 回放无画面或未验收 | 解压时保留案例内日志和截图，以及上一级的 `receipt.json` 和 `runs.jsonl`。使用完整案例目录启动回放 |

项目代码以 [MIT 许可证](LICENSE)发布。OCR 文件许可证见[资源目录](Document/Week6/resources/tesseract/LICENSE)。
