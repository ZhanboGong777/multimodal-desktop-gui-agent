# 结项补测说明

本次补测沿用 [Week 8 交付基线](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/tree/32ccea659268a54e80023d6a487d5e66aa8e7dc7)，日期为 2026 年 12 月 10 日。原周报、Week 7 的 40 次正式评测和结项提交继续按原版本引用。

| 复核缺口 | 本次结果 | 本次证据的范围 |
| --- | --- | --- |
| W1 工程博客阅读清单 | 补读四篇官方工程文章，记录发布日期和对应的实现问题。另找到 W2 Windows 的真实感知原始日志 | 本次补读有单独日期。历史 Mac MPS 张量执行回执仍缺。详见[阅读补记](Week1_工程阅读补记.md) |
| W2 原生点击、键入、滚动和拖拽 | Windows 11 的独立测试窗收到全部操作。显示器为 2560×1600，测试窗 DPI 为 144。补测发现 PyAutoGUI 0.9.54 的 Windows 滚轮量和点位处理有问题，修正后，窗口实际收到向下滚动事件 | 窗口使用物理像素定位，捕获与控制的映射比例为 1.0。键入仅为测试窗中关闭 IME 的 ASCII 样例。见[修复前回执](evidence/windows_before_wheel_fix.json)、[修复后回执](evidence/windows.json) |
| W4 关闭应用后的进程退出 | 只对本次新启的测试进程送一次 Alt+F4。窗口关闭回调触发，原窗口句柄消失，已持有的进程句柄返回退出码 0 | 对象为独立测试窗。早期 T05 的结果仍按当时的视觉验收单列。见[进程及动作回执](evidence/windows.json) |
| Linux X11 原生控制 | Debian 容器中的 1024×768 和 1600×900 X11 显示均完成真实截图、OCR、点击、文字输入、滚动、拖拽和关闭。1600×900 下还让宿主 Ollama 模型依据截图选择第一下点击，经刷新截图重新定位，按钮状态随后显示 `MARKED OK` | 测试使用真实 X11 后端以及隔离的 Openbox/Xvfb。模型在 Windows 宿主运行，Linux 运行感知、规划客户端和输入。后续键鼠原语按验收脚本给定。见 [1024×768 回执](evidence/linux_x11_1024.json)、[1600×900 模型闭环回执](evidence/linux_x11_model_1600.json) |
| W7 中等及困难任务大视口复测 | 1600×900 隔离 Edge 上，展品加入候选通过，耗时 58.229 秒、2 次请求、2 次点击。保存行程通过，耗时 117.995 秒、4 次请求、4 次点击。两项的终态文字、应用状态、事件次序及输入记录均通过 | 分段条件预设，模型根据每阶段当前截图选择控件。两个案例各跑一次，均未触发重试。原正式评测中的中等和困难任务结果依旧按历史账本引用。见[两项复测账本](evidence/staged_runs.jsonl)及[状态和事件复核](evidence/browser_checks.json) |
| W8 看板模型驻留前后计时 | 1024×768 下一组顺序对照。模型运行前未驻留的这一轮为 55.355 秒，模型 HTTP 用时 48.140 秒。已驻留的一轮为 35.103 秒，模型 HTTP 用时 25.500 秒。两次均为一次请求、一次点击、三项终态核验通过 | “未驻留”以 Ollama `api/ps` 运行前结果为准。系统文件缓存没有清理，后台负载也未单独控制。见[计时与回执](evidence/browser_checks.json) |

大视口复测终态可见 [展品加入候选](evidence/catalogue-03_after.png) 和 [行程已保存](evidence/travel-05_after.png)。Linux 原生窗口 [点击前](evidence/linux_x11_model_1600_before.png) 和 [点击后](evidence/linux_x11_model_1600_after_mark.png) 的截图由项目直接捕获。

## 复验入口

Windows 可在仓库根目录启动下列脚本。脚本新建独立测试窗，在每次派发前检查前台窗口归属和坐标。使用可见、未锁屏的测试桌面，期间避免切换前台窗口。输出目录须为新目录。

```powershell
& $projectPython scripts/week8_native_input_supplement.py --execute --out ./outputs/windows-native-recheck
```

Linux 依赖可用本目录的 Dockerfile 构建。运行时在容器内开启隔离的 Xvfb 和 Openbox。以只读方式挂载源码，并把结果目录单独挂载。`WEEK8_ISOLATED_X11=1` 用于表明显示专为这次试验启动。单纯复验原语时将容器网络关闭。模型复验可加 `--model-endpoint http://host.docker.internal:11434/v1`，把测试窗截图交给可从容器访问的宿主 Ollama。脚本也接受回环地址的本机 Ollama `/v1` 端点。

```bash
Xvfb :77 -screen 0 1600x900x24 -ac -nolisten tcp &
export DISPLAY=:77
export XAUTHORITY=/tmp/week8-test.auth
touch "$XAUTHORITY"
# Xvfb 和窗口管理器就绪后运行。
xdotool getdisplaygeometry
openbox >/tmp/week8-openbox.log 2>&1 &
WEEK8_ISOLATED_X11=1 python scripts/week8_native_input_supplement.py --execute --out /evidence/linux-native-recheck
```

浏览器复测沿用现有参数。先按[交付 README](../../../README.md#从源码开始)配置 Python、Node、Playwright、OCR 和本地模型。`week7_benchmark.py` 正常退出只说明试验完成。还需核对计数、动作回执、最终画面和应用事件。

```powershell
& $projectPython scripts/week8_profile.py --out ./outputs/board-residency-recheck --node $node --playwright $playwrightModule
& $projectPython scripts/week7_benchmark.py --out ./outputs/staged-large-recheck --node $node --playwright $playwrightModule --width 1600 --task-id catalogue-03 --task-id travel-05 --retest-candidate --staged-recovery
```

Windows 滚轮一格对应 120 个单位。修复在有指定位置时先移动指针，再按格数派发事件。按派发时间核对，测试窗收到 −240 单位，与向下两格的请求一致。回归同时检查 Windows 的定位和当前位置两种调用，以及其他系统的原调用参数。[微软 Win32 滚轮文档](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-mouse_event)

Windows 11 / Python 3.12 的 UTF-8 环境中，全量回归 3,857 项通过，相关定向回归 241 项通过，Ruff 通过。[复验记录](evidence/checks.json)

## 仍待补证

Mac 的原始 MPS 与早期输入回执需要原设备或同期日志。W5 挂起期间无采样，峰值保持未知。Linux 部分仍缺实体安装及 Wayland 验收。Windows 补测使用一个物理显示器，混合 DPI、多显示器和更多独立原生软件仍有待单独实测。W7 这两个受控流程可以运行，开放任务的自动分解稳定性仍以正式评测为准。
