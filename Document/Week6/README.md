# Week 6 使用说明

[Week 6 实验报告（PDF）](Week6_实验报告.pdf)记录了正常流程、审阅被拒后的恢复和 OCR 对照。

第 6 周在两个独立的 Windows 测试窗口中验证正常流程和故障恢复，使用的是同一版 2.1.0 源码。当周通过 3,803 项测试，pytest 用时 664.89 秒，Ruff 也通过。

早期版本可查[发布清单](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/87f1cf2580b0476bb84ee21b6d50ca20a5125bc2/Document/Week6/DELIVERY_MANIFEST.json)、[实现状态](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/87f1cf2580b0476bb84ee21b6d50ca20a5125bc2/Document/Week6/IMPLEMENTATION_STATUS.json)、[阶段测试](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/87f1cf2580b0476bb84ee21b6d50ca20a5125bc2/Document/Week6/Week6_Phase1_Test_Report.md)和[发布记录](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/87f1cf2580b0476bb84ee21b6d50ca20a5125bc2/Document/Week6/Release_Notes.md)。这些文件记录的是当时的目录和哈希。

## 任务分解与执行

在 CLI 里给出完整任务和最后需要看到的文字。默认的 `semantic_subtasks` 模式先让模型生成至少两个依次完成的目标，再让动作规划读取每步的新截图、定位控件。拆解只使用任务、最终条件和必要的逻辑反馈。Python API 的默认模式是 `observed_departure`，可传入 `protocol_mode="semantic_subtasks"` 使用相同的拆解流程。

程序在操作前和操作后都检查阶段文字。只有输入已确认，且原先不成立的条件在新画面上成立，才计为完成。最终文字另外检查。文字校验用不区分大小写的子串匹配，验收时还比对应用事件和前后画面。

阶段条件提前成立时，程序会请模型重订剩余目标。输入后若没达到条件，下一轮只给原目标，以及缺少或不该出现的文字。已完成的目标会跳过，之前的失败会留在日志里。

识别到文字的控件，用新旧截图核对文字和控件 ID。没有文字的图形控件仍可用视觉位置定位。输入结果不明、用户取消或动作记录不全时停止。拆解、动作规划、格式修正和恢复共用同一请求、动作和时间预算。

## 安装

支持 Python 3.11 至 3.13，本轮实际使用 3.12。从源码安装前先安装 requirements.txt 所列的运行依赖。CLI、配置和实验材料从源码目录使用。

```powershell
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install -r requirements.txt
& $projectPython -m pip install -e .
```

## 首次运行

先在仓库根目录检查输入。`--validate-only` 不调用模型、截屏或输入，也不创建运行目录：

```powershell
& $projectPython scripts/week6_agent_cli.py --instruction "Prepare the GREEN report for project ALPHA, review it and commit it locally in Week6 Local Lab" --expect-text "LOCAL COMPLETE" --expect-text "Project ALPHA" --expect-text "Theme GREEN" --validate-only
& $projectPython scripts/week6_agent_cli.py --workflow configs/week6_example_workflow.json --validate-only
```

要运行下面的例子，先按[安装说明](../../README.md#从源码开始)配置 Tesseract。另开一个 PowerShell，在仓库根目录启动测试窗口。每次使用一个尚未创建的目录，运行时保持该窗口在前台。

```powershell
.\.venv\Scripts\python.exe scripts/week6_local_lab.py --directory ./outputs/week6-lab-normal --mode normal
```

实际模型依赖本机 Ollama 服务和 `qwen3-vl:8b-instruct`。本轮固定 digest 为 `70e58e37beb15464e19aa903dedb2cba828b89c0fb186f75ff2738c7347b96eb`；复现时应核对完整 digest，标签本身不能保证字节不变。任务分解和动作规划均使用该模型；`--text-model`可显式指定任务分解模型，两层共用预算。模型权重不在 wheel 或源码包中，也不是 Week 5 C11 adapter。

```powershell
ollama pull qwen3-vl:8b-instruct
$env:GUI_AGENT_API_KEY = "ollama-local"
& $projectPython scripts/week6_agent_cli.py --config configs/week6_role_models.yaml --instruction "Prepare the GREEN report for project ALPHA, review it and commit it locally in Week6 Local Lab" --expect-text "LOCAL COMPLETE" --expect-text "Project ALPHA" --expect-text "Theme GREEN" --provider openai_compatible --base-url http://127.0.0.1:11434/v1 --model qwen3-vl:8b-instruct --text-model qwen3-vl:8b-instruct --planning-attempts 24 --model-requests 32 --max-actions 20 --task-timeout 7200
```

这条命令默认为 dry-run，仍会观察界面并调用模型。需要实际输入时加 `--execute`。启动 CLI 后切回测试窗。终端询问时先检查计划，输入 `y` 确认，然后在倒计时内切回测试窗。历史验收通过专用窗口的输入桥完成。上述 CLI 在本机使用项目的原生输入后端，已有运行目录会保留。

`--workflow` 是调用方预写的有序流程入口，与 `--instruction` 互斥。旧 `observed_departure`、`rolling_actions` 保留兼容用途；后者的逐动作规划不等于模型生成语义目标序列。

## OCR 环境与测量范围

`configs/week6_accuracy_persistent.yaml` 显式启用持久化 Tesseract C API，采用英中资源、screen 处理、2 倍缩放和 0.5 置信度阈值。每帧结束清理识别结果与自适应状态。默认配置仍为 `configs/week4.yaml`，未安装 DLL 的机器不会默认进入持久化路径。

将配置中的 Tesseract DLL 和语言数据目录改成本机路径。安装在默认位置时，DLL 通常是 `C:/Program Files/Tesseract-OCR/libtesseract-5.dll`。缺少文件或 C API 函数时明确失败，不静默换后端。语言文件、来源与许可证保存在 `Document/Week6/resources/tesseract/`，系统 DLL 不随包分发。

新留出含 8 张完整标注合成画面、64 个文字标签和 48 个矩形。候选文字 F1 为 93.6508%；持久化路径的两批预热完整帧中位数分别为 108.291、109.888 ms。完整帧口径从 PNG 解码到预处理、OCR 及坐标/轮廓输出，不含系统截屏、模型和输入。冷启动仍比英文基线慢。另有一张真实保存图的配对测量，其标注区域各方案均识别 5/5 标签、2/2 按钮，没有准确率提升；持久化路径也不普遍快于英文路径。

完整的性能采样和分析输出可在 [Week 6 历史性能记录](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/tree/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week6/results/perception_benchmark) 查看。交付分支保留回归测试用的截图、清单和基线实现。

## 状态与证据

```powershell
& $projectPython -S scripts/week6_status.py --run-dir outputs/week6/your_run_id
& $projectPython -S scripts/week6_status.py --run-dir outputs/week6/your_run_id --watch --interval 1
```

状态包含当前目标、累计已验证目标数、当前计划总数、动作与规划用量。顶层转发活动子任务的计数，完成数只来自外层验证台账。更新由事件触发；长模型等待可能显示 stale，不能因此推断进程退出。

复查时同时阅读原生方案、固定目标条件、逐目标台账、输入回执、应用事件、最终观察和真实进程退出记录。脚本正常退出、记录格式通过、目标成立和实际业务操作完成分别判断。历史失败、无效条件、未知输入及未通过审计的终点画面全部保留，不与后续尝试拼接成成功。

这两组验收针对同一个 Windows 测试应用。跨应用和不同分辨率的结果见[第 7 周评测](../Week7/README.md)。

## 可选图形候选细节

configs/week6_role_models.yaml显式开启planning.visual_candidate_details，默认PlanningConfig仍为false。该路径在完整原图后附上当前无OCR匿名轮廓的原像素裁图，最多8张、总面积100万像素，不补写标签。可读控件必须在原生回复中提供非空target_text，刷新时同时核对文字与ID。附图处理和模型推理开销不在原OCR基准耗时中，实际任务墙钟已包含这些开销。

## 本轮实际验收

| 场景 | 已确认输入 | 规划 | HTTP | 未确认输入 | 失败目标尝试 | 墙钟秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| normal_048 | 4 | 5 | 5 | 0 | 0 | 385.157 |
| transient_027 | 5 | 6 | 6 | 0 | 0 | 366.703 |

[正常场景](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week6/results/full_requirements_20261028/review/normal048_root_acceptance_003.json)与[恢复场景](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week6/results/full_requirements_20261028/review/transient027_root_acceptance_003.json)使用相同冻结源码和模型digest。恢复场景实际经历应用审阅拒绝和重新观察后的重试，再完成本地提交。两组均为一个高层分解轮次、两个成功目标，无失败语义目标；一次审阅拒绝和重试发生在第二目标内。正常场景第二步辅助时效检查超限后仍输入的操作偏差已披露。动作提示性检查与真实应用结果分别保留。历史审计核对了模型目标、输入回执、前后画面和应用事件。

[完整回归](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week6/results/full_requirements_20261028/full_validation_007/root_audit_001.json)、[冻结记录](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week6/results/full_requirements_20261028/auditor_prompt_sync_001/final_source_freeze_001.json)、[详细实验记录](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/87f1cf2580b0476bb84ee21b6d50ca20a5125bc2/Document/Week6/Week6_Robustness_Report.md)与[开发尝试索引](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week6/results/full_requirements_20261028/live_attempts_index_016.json)分别保存。旧文档见[历史清单](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week6/history/pre_final_acceptance_20261101_016/manifest.json)。
