# Week 8 演示面板

[结项报告（PDF）](Week8_项目结项报告.pdf) · [系统演示（MP4）](Week8_系统演示视频.mp4)

## 启动与预检

先按[安装说明](../../README.md#从源码开始)配置 `$projectPython` 和 `$playwrightModule`，然后在仓库根目录运行。

```powershell
& $projectPython scripts/week8_demo.py --preflight --playwright $playwrightModule
& $projectPython scripts/week8_demo.py --smoke --playwright $playwrightModule
& $projectPython scripts/week8_demo.py --playwright $playwrightModule
```

`--preflight` 会报告 Python、Node、Playwright、Edge、OCR 和本地模型的状态。`--smoke` 先做同样的预检，再从独立的看板页截图，检查 OCR 是否识别到 `Board overview` 和 `Focus view`，最后检查浏览器是否正常退出。预检和启动检查都不请求模型推理。冒烟测试的图片和 `report.json` 保存在 `outputs/week8-demo/smoke_*`。

想在冒烟测试时看到窗口可加 `--headed`。启动面板时加 `--no-open`，终端会给出面板地址。

## 面板里的三项任务

| 任务 | 运行过程 |
| --- | --- |
| 把看板切到专注视图 | 模型选中 `Focus view`，点击后看板只显示未完成的任务。 |
| 把琥珀花瓶加入候选名单 | 打开 `Amber Vase`，从新截图定位加入候选的按钮。 |
| 保存 Harbor Walk 行程 | 打开条目、建草稿、加入活动、保存。每步都重新截图。 |

点「开始演示」后，右侧会更新截图，结束时显示前后画面和事件。勾选「同时打开 Edge」可直接看独立窗口，计时结束后画面留 8 秒。运行记录写在 `outputs/week8-demo/`，服务用 `Ctrl+C` 退出。

展品和行程的阶段条件事先写好，模型负责在当前截图上选择控件。方案为空、规划请求失败或方案明确报错时，程序会先检查本轮有没有发出输入，再截一张图。只有当前阶段还未发生变化，且没有已发出或结果未知的输入，才重试一次。已发出的点击若未能确认下一阶段，程序会停下来。各任务仍有总时限和请求上限。

## 回放与计时

回放用保存下来的截图和记录，命令会直接打开带「已保存回放」标记的面板，回放无需启动 Ollama。选择面板支持的三项任务之一，案例尺寸为 1024 × 768。保留案例目录里的 `row.json`、截图和日志，以及上一级的 `receipt.json` 和 `runs.jsonl`。

```powershell
& $projectPython scripts/week8_demo.py --replay "./outputs/week8-demo/运行目录/catalogue-03_1024x768_a01"
```

把 `运行目录` 换成本机保存的目录。截图缺失、损坏、尺寸不对、前后相同，或记录与所选任务不符时，面板会把该回放标为验收失败。视频节选了看板的实际运行，并用已保存的截图回放展品和行程的操作。

```powershell
& $projectPython scripts/week8_profile.py --out ./outputs/board-repeat --playwright $playwrightModule
```

计时命令用新浏览器上下文连续跑两轮看板，保存用时、请求、动作和结果，也记录每轮开始前的 Ollama 模型驻留状态。`--out` 需用新目录。

## 已验收的结果

Windows 11 上从源码包安装过 2.1.0 wheel，并在源码目录外导入成功。Edge 截图 OCR 冒烟和 Week 6 工作流格式检查均通过。完整自动化回归为 3,857 项，Ruff 也通过。

看板实录和发布前复验均为一次本地模型请求、一次点击。最终文字、应用状态和事件顺序均通过。展品、行程原彩排分别确认了两次和四次点击。原同题计时的模型均已驻留，两轮端到端用时为 29.970 和 29.745 秒，客户端模型调用耗时为 24.171 和 23.766 秒。

后来在 1024 × 768 的看板上补做了一组驻留前后对照，模型未驻留时用时 55.355 秒，已驻留时用时 35.103 秒，两次均通过。这组只核对模型开始前是否驻留，系统文件缓存沿用当时状态。大视口的展品和行程、Windows 原生输入和 Linux X11 窗口补测见[补测记录](supplement/README.md)。正式的 20 项 Week 7 任务见[当周报告](../Week7/README.md)。
