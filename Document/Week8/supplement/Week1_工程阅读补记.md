# Week 1 工程博客补读与早期验证证据

补读及核对日期为 **2026 年 12 月 10 日**。以下文章为这次补读，保留原周报的阅读范围和记录日期。

## 工程博客补读

| 工程文章及发布日期 | 对应项目 | 阅读要点与本项目的关系 |
| --- | --- | --- |
| 2024-10-22，Anthropic， [Developing a computer use model](https://www.anthropic.com/news/developing-computer-use) | Claude 3.5 Sonnet Computer Use | 文章说明早期模型通过截图推算鼠标位置，再由外部工具执行。这与本项目区分「模型给出的落点」「坐标换算」「实际输入成功」三个检查点直接相关。模型识别到目标后，仍应核对位置和当前画面。 |
| 2024-12-19，Anthropic， [Building effective agents](https://www.anthropic.com/research/building-effective-agents) | 大模型 Agent 的工程模式 | 文章区分按预定义步骤运行的工作流与由模型动态决定下一步的智能体。按这一区分，课题的模型语义拆解与 Week 8 演示的预设阶段应分别描述。演示能验证新截图定位和阶段核验，模型自动拆解的证据来自相应的原生验收和正式评测。 |
| 2026-04-08，Anthropic， [Scaling Managed Agents: Decoupling the brain from the hands](https://www.anthropic.com/research/managed-agents) | Claude Managed Agents | 文章将工具调用循环、执行环境和会话事件记录划成独立接口。这个设计可以解释本项目为什么要分开查询模型请求、执行回执和业务结果。本项目对输入结果未知的情况有单独处理，不能用日志重新派发未核实的输入。 |
| 2026-06-23，ByteDance Seed， [Seed2.1 Officially Released: Advancing AI Productivity](https://seed.bytedance.com/en/blog/seed2-1-officially-released-advancing-ai-productivity) | Seed2.1 通用 computer-use agent | 文章介绍同一模型根据任务在 GUI 动作和其他工具之间选择，并用移动端及桌面基准分别观察能力。本项目的原生输入和隔离 Edge 输入也应按执行后端分别报道。文章中的发布方基准与本项目的本地测试任务有各自的环境和样本口径。 |

前两篇提供电脑操作与任务组织的背景，2026 年的两篇分别补充工程边界和近期多模态操作路线。本次补读用于核对设计依据，未重跑外部系统。

## Week 1–2 早期记录复核

下表所列 `outputs/` 原始日志和截图保存在本机。公开仓库提供相应历史周报。

| 原有主张 | 本轮找到的依据 | 可以核实的范围 |
| --- | --- | --- |
| Week 1 Mac 完成基础可撤回输入 | 同期 [Week 1 实验报告 §6.3](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/ed17b5cc/Document/Week1/Week1_Experiment_Report.md) 记载约 40 像素移动及 Shift 按下、释放，历史脚本的 `--execute` 与记录一致。 | 保留为同期报告记载；未找到原始终端、输入回执或 Mac 当次画面。这一检查本身不包含点击、文字输入或拖拽。 |
| 早期 Mac 的 MPS 条件 | [Week 1 环境文档 §3](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/ed17b5cc/Document/Week1/Week1_Development_Environment_and_Dual_Device_Workflow.md) 明载 PyTorch 编译含 MPS，后台进程中 `torch.backends.mps.is_available()` 返回 `False`。[Week 2 报告 §3](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5551a014/Document/Week2/Week2_Experiment_Report.md) 的环境表较晚记为可用。 | 两条记录分别引用，保留启动上下文差别。未找到 Week 2 Mac 终端输出或 MPS 张量执行回执，不能据此宣布第 1 周实测 MPS 通过。同期 Windows CUDA 检查仍按当时实验报告记录。 |
| Week 1 Windows 截图和图像处理 | `outputs/week1/` 的 3 个 PNG 可解码，均为 2560×1600，分别为彩色、灰度、二值，二值仅有 0 和 255。磁盘所见最近写入时间是 **2026-09-21 19:46 +08:00**。 | 这些文件证明早期截图和 OpenCV 输出存在；日期在第二周，无法将它们认证为第一周当次取样。Week 1 的 `cuda:0` 操作通过由周报告支持，未找到独立终端回执。脚本的 512×512 与环境报告另列的 2048×2048、0.049 秒应单列。 |
| Week 2 Windows 真实感知 | `outputs/week2/20260921_215404/` 有原图、边界框图、`perception.json`、`run_summary.json` 和 `run.log`。JSON 时间为 2026-09-21 19:54:07 +08:00，原图和标注图均为 2560×1600，标注确有像素改动。该次采集 265.897 毫秒，Tesseract 识别 1,633.384 毫秒，263 个文字框及 200 个轮廓候选，截图与控制尺寸相同。 | 这一次真实运行的日志明确回退到 Tesseract，动作、执行结果和干跑字段均为空。它支持截图、文本框、边界框、定位数据的生成。PaddleOCR GPU 及多次采集分布仍来自历史报告，未找到这些批次的逐次原始记录。也未找到报告 §3 提到的独立 `Week2_Windows验证结果.md`。 |
| Week 2 跨端原生输入 | [Week 2 报告 §9–10](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/blob/5551a014/Document/Week2/Week2_Experiment_Report.md) 记载 Mac 实际拖拽 (400,400)→(800,600)、受控移动及干跑示例；点击、输入、滚动、拖拽四类另有假后端测试。已检查项目周目录、输出目录、历史 Git 树和现有环境文档。 | 未定位 Mac 拖拽的逐案原始记录，也未找到 Week 2 Windows 的实际点击、键入、滚动或拖拽回执。保留实现和单测通过、Mac 历史报告所记实测及 Windows 原始感知三方面证据。后续周次的原生输入不能替代 Week 2 当时的回执。 |

本轮只读核对文件和原始来源，未重新调用模型、控制桌面或重跑历史试验。
