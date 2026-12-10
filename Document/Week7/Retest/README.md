# Week 7 重复评测与改进试验

原评估从提交 `d327be7794fa4c1b505fc75cbab09dede64bf926` 复核。独立审计重新核对了 40 次正式运行和 351 张截图，原通过数为 11 次。复测选取 1600 × 900 下四项有明确基线的任务。

| 任务 | 难度 | 复测关注点 |
| --- | --- | --- |
| `inventory-01` | 简单 | 紧凑视图按钮在大视口的整屏 OCR 候选中缺失 |
| `travel-05` | 困难 | 语义拆解生成的中间目标缺少可验证条件 |
| `board-01` | 简单 | 原先通过的专注视图任务作为对照 |
| `catalogue-03` | 中等 | 展品名称及随后出现的候选操作需要定位 |

原配置和候选配置各运行两轮，每轮从全新应用状态执行同样的四项任务。两组使用同一模型、截图尺寸、任务指令、运行预算和独立评分。任务成功仍由最终文字、应用状态、事件顺序和已确认输入共同决定。样本按任务配对，先完成原配置，再运行候选配置。耗时用于描述这四项实际运行。

## 候选改动

- 对整屏 OCR 补充局部识别。附加文字来自当前截图的候选框，坐标映射回同一张截图。动作绑定继续用新的观测校验。
- 在语义计划的生成约束中要求每个子目标至少含一项可观察的文字条件。可以提交文字出现条件、文字消失条件或两者。运行时仍检查条件是否在操作后成立。

这些改动通过评测脚本的 `--retest-candidate` 开启，执行时记录候选策略标识及源码摘要。

## 两轮对照结果

| 指标 | 原配置 | 候选配置 |
| --- | ---: | ---: |
| 通过次数 | 2/8（25%） | 4/8（50%） |
| 失败次数 | 6 | 2 |
| 阻断次数 | 0 | 2 |
| 平均执行时间 | 93.62 秒 | 62.01 秒 |
| 模型请求总数 | 30 | 20 |

| 任务 | 原配置通过 | 候选配置通过 | 原配置平均耗时 | 候选配置平均耗时 |
| --- | ---: | ---: | ---: | ---: |
| `inventory-01` | 0/2 | 2/2 | 109.92 秒 | 27.12 秒 |
| `travel-05` | 0/2 | 0/2 | 38.64 秒 | 104.62 秒 |
| `board-01` | 2/2 | 2/2 | 30.46 秒 | 29.94 秒 |
| `catalogue-03` | 0/2 | 0/2 | 195.48 秒 | 86.38 秒 |

局部 OCR 在原始库存截图中补出了五个控件文字，包括 `Compact view`。两次模型实跑都只发出一次点击，应用记录了紧凑视图状态。局部 OCR 每帧最多读取 24 个当前截图的轮廓区域，并单独归一化各区域的文字明暗。两轮共读取 268 个区域，记录的补读错误为 0。

展品任务两轮都从零输入推进到打开 `Amber Vase`。详情页的候选已包含 `Add to shortlist`。一轮的下一次规划未给出动作，另一轮的模型请求超时。两轮都没有加入候选。

行程任务在候选配置的两轮中都生成了格式有效的计划，并执行了打开、建草稿和加入草稿三个应用事件。计划要求出现的中间文字没有出现在页面上，流程随即阻断。约束输出能补上校验字段，字段的内容仍要与实际可见状态对应。

独立审计核对了 [16 次配对复测](retest_audit.json) 的回执、原始记录、状态、事件和截图。成功率差异适用于这四项任务和本次选定的大视口。耗时的分母包含失败和阻断，且两组按先原配置、后候选配置的顺序运行。

## 困难任务的追加试验

保留候选 OCR、任务和总预算，将 `travel-05` 切换到系统已有的逐步规划模式，再独立运行两次。最终文字、应用状态和必要事件顺序继续按原任务评分。两次均打开了行程并建了草稿，第三次模型请求一次超时、一次返回规划错误，两次均未继续保存。耗时分别为 147.03 秒和 81.07 秒。两次试验单列在 [追加审计](rolling_exploration.json)。

目前最稳定的改善是局部 OCR 恢复了原先不可绑定的控件。多步任务还需要在每次输入后确认当前阶段，以及处理下一次规划无动作、报错或超时的情况。103 项目标绑定、语义输出约束与统计回归测试均通过。

## 复跑命令

运行条件沿用 [Week 7 评测说明](../README.md)。第一条命令在[正式评测提交](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/tree/d327be7794fa4c1b505fc75cbab09dede64bf926)运行。其余命令使用[复测提交](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/tree/743751b871a3d8472a4cb408a5c0385229de48c5)。两边都用绝对路径设置 `$projectPython`、`$node` 和 `$playwrightModule`。在不同目录检出两个提交，但使用同一份 Node.js、Playwright 和内容相同的 OCR 配置。`$baselineCheckout` 指向正式评测的检出目录。四轮分别把 `$out` 设成 `$runsDirectory` 下的 `baseline_001`、`baseline_002`、`candidate_001`、`candidate_002`。给 `$auditJson` 和 `$rollingOut` 单独指定输出路径。

```powershell
& $projectPython -B scripts/week7_benchmark.py --out $out --node $node --playwright $playwrightModule --width 1600 --task-id inventory-01 --task-id travel-05 --task-id board-01 --task-id catalogue-03
& $projectPython -B scripts/week7_benchmark.py --retest-candidate --out $out --node $node --playwright $playwrightModule --width 1600 --task-id inventory-01 --task-id travel-05 --task-id board-01 --task-id catalogue-03
& $projectPython -B scripts/week7_retest_audit.py --baseline-root $baselineCheckout --runs-root $runsDirectory --out $auditJson
& $projectPython -B scripts/week7_retest_rolling.py --out $rollingOut --node $node --playwright $playwrightModule
```
