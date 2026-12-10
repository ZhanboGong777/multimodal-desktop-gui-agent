# Week 5 训练与评估

本目录保留 Week 5 的训练、评估及 C11 适配器说明。对应源码见 [Week 5 原提交分支](https://github.com/ZhanboGong777/multimodal-desktop-gui-agent/tree/week5-submission)。

- [第 5 周原实验报告](Week5_Final_Report_20261017.md)：训练前后对照、原16项离线门槛、12条实机范围与失败诊断。
- [复现与加载](Reproduction.md)：依赖、数据格式、C11训练入口和LoRA加载。
- [公开结果](results/summary.json)：实际训练计数、离线分项、实机候选划分与权重SHA256。
- [来源索引](results/provenance.json)：实验源码、权重及历史记录的校验信息。
- [LoRA](../../artifacts/week5/c11/)：实际C11保存权重，基座模型另行准备。
- [原提交与文件校验](GitHub_Submission.md)。

需要验证 Week 5 原提交时，在 `week5-submission` 的 `d180710` 检出目录运行 `python scripts/week5_verify_submission.py`。该清单校验原提交的文件字节。

最终基座为Qwen2.5-VL-3B-Instruct。恢复的历史源码还包含早期Qwen2-VL、pointer与spatial head方案；这些方案的测试不等于最终C11训练或桌面验收。最终12条由3版提示、5个有成功结果的执行候选分段核验，不能写成单一提示12/12。
