# Week 7 系统全面评估与性能分析

本周以 Week 6 的提交 `02f21b2788650e77b2e2eaf271cf5c77625f0aa5` 为基线。任务集包含 20 个界面操作任务，每个任务在 1024 × 768 和 1600 × 900 两种视口各运行一次。四个应用为库存管理、行程规划、任务看板和展品目录，分别维护独立的状态和事件记录。

报告的公开记录使用相对路径或工具名称表示实验目录和依赖位置。结果、计数、收据及源码摘要沿用原实验记录。

## 运行条件

- Windows 下的 Edge 无头运行，每次创建全新浏览器上下文。所有页面由本地测试代码渲染，鼠标和键盘事件只发送到该页面。
- 同一个本地 `qwen3-vl:8b-instruct` 实例承担视觉动作规划和复杂任务拆解。模型由 Ollama 提供，完整摘要见运行清单。
- Week 6 的感知、规划、动作校验、重试和记录代码直接参与评测。测试脚本接入浏览器截图和输入，保留原始像素尺寸、Tesseract OCR 与候选文本。受本机模型上下文限制，两种条件统一关闭附加候选裁图。
- 简单和中等任务采用 `rolling_actions`，困难任务采用 `semantic_subtasks`。三档分别使用 4/7/12 次动作预算、4/7/14 次模型请求预算和 110/205/410 秒任务预算。两种视口使用同一档预算。

## 复跑

在项目根目录，用已安装项目依赖的 Python 3.12 执行。下例 `$node` 和 `$playwright` 指向本机 Node.js 可执行文件和 Playwright 模块的绝对路径。Ollama 需已运行且持有固定摘要的模型。Tesseract 库及语言数据路径见 `configs/week6_role_models.yaml`。

```powershell
python -u scripts/week7_benchmark.py --out ./outputs/week7-run --node $node --playwright $playwright
python scripts/week7_audit.py --campaign ./outputs/week7-run --out ./outputs/week7-audit.json
python scripts/week7_summarize.py --input ./outputs/week7-run/runs.jsonl --output-directory ./outputs/week7-summary
```

使用带 Pillow 和 python-docx 的工作区 Python 执行图表和报告命令。图表默认使用 Windows 的微软雅黑，复跑者也可用 `--font` 指定支持中文的字体。

```powershell
python scripts/week7_plot.py --summary ./outputs/week7-summary/summary.json --output-directory ./outputs/week7-charts
python scripts/week7_render_report.py ./Document/Week7/Week7_系统全面评估报告.md ./outputs/Week7_系统全面评估报告.docx
```

在新目录启动正式评测。基础设施中断时可对原命令追加 `--resume`。恢复会核对模型、评测代码和任务清单，保留已提交的任务行及中断前的现场文件。正式结果保留任务级失败和阻断。`--task-id` 和 `--width` 用于独立试跑。

## 评分

通过要求同时满足运行时的最终文字校验、指定应用状态、所需界面事件顺序和完整的动作账目，并至少确认一次成功输入。模型使用截图和感知结果。应用状态和事件记录在运行前用于确认起始状态，在运行后用于独立判定。

成功率按通过次数除以尝试次数计算。平均耗时从调用任务运行器到运行器返回，包括截图、OCR、推理、操作、校验、重试和记录，另列成功样本的平均耗时。动作错误率按执行器返回失败的次数除以执行器调用次数计算。规划失败、执行前的目标校验拦截及应用终态不符单列。动作调用为零时，该项错误率留空。

## 评估报告和数据

- [系统全面评估报告 PDF](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week7/Week7_%E7%B3%BB%E7%BB%9F%E5%85%A8%E9%9D%A2%E8%AF%84%E4%BC%B0%E6%8A%A5%E5%91%8A.pdf) · [Word](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week7/Week7_%E7%B3%BB%E7%BB%9F%E5%85%A8%E9%9D%A2%E8%AF%84%E4%BC%B0%E6%8A%A5%E5%91%8A.docx) · [Markdown](Week7_系统全面评估报告.md)
- [20 项任务清单](tasks.json) · [40 次逐条记录](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week7/results/runs.csv) · [分组指标](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week7/results/grouped_metrics.csv) · [独立审计](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week7/results/audit.json)
- [应用和视口的成功率及执行器错误率](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week7/results/charts/outcomes_by_app_viewport.png) · [难度和视口的平均耗时](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5f13c19b89c099a2c1fa86eaa5df03f6d781c229/Document/Week7/results/charts/elapsed_by_difficulty_viewport.png)

40 次正式运行通过 11 次，失败 25 次，阻断 4 次。全部通过项均为单步任务。独立审计复核了 40 次运行和 351 张截图。实际 Edge 的固定操作路径检查在两种视口各完成 20 项任务，单独验证了应用状态和评分条件。

[重复评测与改进试验](Retest/README.md) 记录了四项任务的两轮对照及候选配置。

完整逐案截图和运行日志随报告以 ZIP 分发。可用以下 SHA-256 核对收到的文件。

| 证据文件 | SHA-256 |
| --- | --- |
| `Week7_原始评测证据.zip` | `29c8c599e3d65db77e134964d5444ecf14a7c999202ad1c0fb0014078bd54528` |
| `Week7_复测证据.zip` | `22c6b5ee33e69e61459381fcca24ae1f59a8ced8b0dc26c08aac2e70dd1d91f2` |
