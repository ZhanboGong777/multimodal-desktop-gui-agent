# Week5复现与权重加载

## 环境

在 Week 5 原交付分支 `week5-submission` 的 `d180710` 检出目录运行 `python scripts/week5_verify_submission.py`，可核对该提交的文件哈希。此项检查只需要 Python 标准库。

使用Python 3.12和独立虚拟环境。原实验记录的版本为torch 2.14.0+cu126、transformers 4.57.6、peft 0.18.1、accelerate 1.12.0、bitsandbytes 0.49.0、Pillow 12.3.0。`requirements-week5.txt`固定Python依赖，CUDA版PyTorch按目标机器单独安装。CPU 测试无需下载基座模型。其中的损失计算用例需要 PyTorch，装 CPU 版即可。

```powershell
python -m venv .venv-week5
$week5Python = '.\.venv-week5\Scripts\python.exe'
& $week5Python -m pip install -r requirements-dev.txt -r requirements-week5.txt
& $week5Python -m pip install -e .
& $week5Python -m pytest -q tests/test_week5_c11_submission.py
```

## 现有LoRA

权重位于`artifacts/week5/c11/adapter_model.safetensors`，SHA256为`58b005e9fa13e20df15f28ca09c71c0d61c71617abfeb96d17456982a810a54b`，288个FP32张量、3,686,400参数。它需要`Qwen/Qwen2.5-VL-3B-Instruct`固定revision `66285546d2b821cf421d4f5eb2576359d3770cd3`。

基座不在仓库内。取得该固定版本后保存在`models/Qwen2.5-VL-3B-Instruct/`，包括模型、tokenizer及processor文件。可用huggingface_hub显式下载：

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
    revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
    local_dir="models/Qwen2.5-VL-3B-Instruct",
)
```

加载实际最终权重：

```python
from gui_agent.finetuning.c11_training import recipe
from gui_agent.finetuning.training import load_model_and_processor
model, processor = load_model_and_processor(
    recipe("models/Qwen2.5-VL-3B-Instruct"),
    adapter_path="artifacts/week5/c11", for_training=False,
)
```

在上述虚拟环境的 Python 中运行这段代码。加载会使用本地文件、NF4双重量化、BF16、SDPA，不会自动下载，也不操作桌面。公开adapter_config把原本机路径改为模型ID并补上revision；权重字节没有改动，两份配置哈希分别记录在summary中。使用前同时核对基座上游许可。

## 数据与新训练

原C11为1458条保留数据加1024条ShowUI新增标注，共2482条；其中ShowUI共2048条、101张公开截图。ShowUI固定源revision为`0d190dfee8ca2cb24f1a7157f8bdde52845d5348`。本仓库不重新分发原始训练截图、微信适配截图、历史评估所用的原始输入。复跑者需要另备数据，仓库中的权重和摘要可用于核对历史结果。

恢复的`week5_download_assets.py`、`week5_prepare_data.py`及`gui_agent.finetuning.data`用于早期ScreenAgent流程。它们的默认Qwen2-VL配置是历史候选，不能当成最终C11命令。最终C11几何、损失、内存实现分别保存在`resized_contract.py`、`structured_ce.py`、`embedding_memory.py`，与实验使用源码逐字节相同。

新增可移植入口`week5_c11.py`把这些数值实现接到独立的新数据资格检查和训练流程。这个入口已通过 CPU 检查。历史 C11 的 GPU 训练和同配置资源补测是独立记录。

准备自己的JSONL训练集和独立验证集。每行含`sample_id`、`group_id`、`source`、`source_split`、`instruction`、`image_path`、`image_width`、`image_height`、`actions`；图像路径相对该JSONL。actions使用原始截图像素坐标。验证集在sample、group、图像RGB哈希上均须与训练集分离。训练集必须恰好2482行且source_split为train；原测试数据不得混入。历史 C11 的 96 条本地界面适配记录没有 `source_split` 字段，新入口只接收明确标注为 `train` 的数据。

```json
{"sample_id":"example-train-001","group_id":"example-image-001","source":"own_dataset","source_split":"train","instruction":"Click the search control","image_path":"images/example.png","image_width":780,"image_height":600,"actions":[{"action_type":"click","x":100,"y":120}]}
```

以下命令默认只打印计划；加`--execute`才实际准备或训练。输出目录必须不存在，不覆盖、不续训、不跳过失败行：

```powershell
& $week5Python scripts/week5_c11.py prepare --train-jsonl data/processed/week5/train.jsonl --validation-jsonl data/processed/week5/validation.jsonl --base-model models/Qwen2.5-VL-3B-Instruct --output outputs/week5_portable_prepared --execute
& $week5Python scripts/week5_c11.py train --prepared outputs/week5_portable_prepared --output outputs/week5_portable_train --execute
```

prepare仅加载CPU processor，对每行分别编码无标签prefix及完整assistant目标，保留完整JSON/EOS、不截断，核验真实图像网格，保存token资格及固定权重。train重新检查基座树和数据字节，按seed42+epoch顺序跑8轮；微批1、累积8，最后两行按2行平均。结构6／坐标4／其余活动token与EOS2，分母为原shifted活动token数。实际新训练的结果单独记录，不冒充历史C11的权重或通过凭据。

## 历史验收的边界

历史离线16项全部通过，开发bbox为19/24，C11封存留出bbox为15/24。留出Windows图标2/6恰在原最低边界；留出现在已经暴露，不能再作为新留出。公开summary是从原闭合记录提取的历史结果，不是本次CPU测试重新跑出的模型成绩。

报告中的 12 条实机记录来自当时的验收。仓库可复现离线提示与坐标处理，实机记录另外核对了输入、取消和最终消息气泡。

最终C17/C19自然语言提示保存在`gui_agent.finetuning.t04_prompts`，只返回文字，不含原标记或执行权限。提示输入接到`resized_contract.build_messages`时仍只暴露请求、阶段与原生图像信息，不加入答案坐标。
