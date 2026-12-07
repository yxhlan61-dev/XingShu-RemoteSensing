# 星枢智算 · Transformer KV Cache 基线

项目使用 **Pythia-14M** 和 **DistilGPT2** 在 **WikiText-2-Raw** 上执行下一 token 预测。两套模型共享评估入口，分别加载自己的分词器。默认同时运行全量滑窗评估、teacher forcing 单 token 增量评估，以及相同上下文下的逐元素 logits 对照。

## 准备本地环境和资产

在项目根目录使用现有 `.venv`。团队运行环境为 Windows、Python 3.14.0、PyTorch 2.10.0+cu128 和 Transformers 4.57.6。以下命令安装评估依赖并下载固定修订版。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.download_assets
```

首次创建环境时先运行 `python -m venv .venv`，再安装适用于设备的 PyTorch。本次实测使用 `.\.venv\Scripts\python.exe -m pip install torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128`。已有可用的 PyTorch 可以直接复用。

| 目录 | 内容 |
| --- | --- |
| `models/pythia-14m/` | Pythia 最终训练检查点 `step143000`，完整 safetensors、配置、分词文件 |
| `models/distilgpt2/` | DistilGPT2 完整 safetensors、配置、分词文件 |
| `datasets/wikitext-2-raw/` | `wikitext-2-raw-v1` 的 train、validation、test Parquet |
| `archive/promptcc-levir-cc/` | 历史源码、报告及本机保留的权重、数据、第三方源码和原始结果 |

下载器为大文件保存可续传分块，为所有文件校验内容并写入本地 `manifest.json`。运行评价时直接读取项目内的资产。模型修订版、数据修订版与文件选取规则见 [资产清单](configs/assets.json)。历史实验说明见 [原 README](archive/promptcc-levir-cc/README.md)。复跑历史代码时，先进入归档目录，再使用项目原有虚拟环境及归档规范中记录的依赖。

## 运行评估

在项目根目录打开 PowerShell。每个代码块都直接调用项目的 Python，可以单独复制执行。

### 小样本验证

```powershell
.\.venv\Scripts\python.exe -m experiments.golden_run --model pythia-14m --mode cache --prefill-length 16 --decode-steps 8 --sample-count 2
.\.venv\Scripts\python.exe -m experiments.golden_run --model distilgpt2 --mode cache --prefill-length 16 --decode-steps 8 --sample-count 2
```

### 完整测试与固定 Cache 样本

```powershell
.\.venv\Scripts\python.exe -m experiments.golden_run --model pythia-14m
.\.venv\Scripts\python.exe -m experiments.golden_run --model distilgpt2
```

默认按模型和 UTC 时间创建新的结果目录。终端在结束时打印输出路径。也可用 `--output` 指定一个尚未创建的目录。

### 核验两次已完成的运行

项目中已有 `results/golden-pythia` 和 `results/golden-pythia-repeat` 时，可直接复制下面这一整条命令。核验读取已有结果并写出 `results/check-pythia-local.json`。核验自己的运行时，将两个输入路径替换为终端打印的结果目录。

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_reproducibility results/golden-pythia results/golden-pythia-repeat --output results/check-pythia-local.json
```

### 生成对比图与运行单元测试

```powershell
.\.venv\Scripts\python.exe -m scripts.plot_golden results/golden-pythia results/golden-distilgpt2 --output results/golden-comparison
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```


默认参数由 [通用配置](configs/defaults.yaml) 与模型 YAML 合并，命令行参数优先。默认以 CUDA 为首选设备，CUDA 不可用时使用 CPU。可用 `--device cpu` 或 `--device cuda:0` 显式指定。 `--mode parallel` 只运行完整滑窗，`--mode cache` 运行固定样本和匹配并行对照。完整选项见 `--help`。

| 参数 | 正式默认值 |
| --- | --- |
| 推理精度 / 设备 | FP32 / auto |
| 数据划分 / 随机种子 | test / 42 |
| 批大小 / 样本数 | 1 / 100 |
| Prefill / 单 token Decode | 128 / 64 步 |
| 滑窗上下文 / 步长 | 1,024 / 512 token |
| Attention | SDPA |
| FP32 logits 绝对容差 / 相对容差 | Pythia-14M 0.05、DistilGPT2 0.001 / 0.0001 |

`--dtype fp16` 和 `--dtype bf16` 切换模型与缓存精度，NLL 始终在 FP32 上计算。一致性阈值可用 `--atol` 和 `--rtol` 调整。程序会落盘逐元素误差与越限数。FP32 默认在越限时返回非零退出码，FP16 和 BF16 默认记录数值差异供分析，可用 `--strict-consistency` 启用相同退出判定。 `--save-logits` 为缓存模式额外保存逐样本完整词表 logits。100 × 64 个 FP32 预测约占 1.20 GiB 每模型。

## 结果与实验文档

| 文件 | 内容 |
| --- | --- |
| `config.json` | 本次实际使用的配置 |
| `metrics.json` / `metrics.csv` | 指标汇总、耗时和显存，JSON 还包含环境、资产修订版、逐层缓存与 logits 一致性 |
| `parallel_windows.jsonl` | 目标 token 及字节范围、NLL 和 Top-k 计数，以及逐窗 NLL 与 Top-5 指纹 |
| `cache_samples.jsonl` | 固定样本位置、目标 ID、Top-5、逐目标 NLL、logits 指纹、并行对照 |
| `results/golden-comparison/` | 五组 PNG/PDF 图和跨模型汇总 CSV |

- [Pythia-14M 与 DistilGPT2 模型架构分析](docs/MODEL_ARCHITECTURES.md)
- [WikiText 数据集与任务评价机制](docs/WIKITEXT_EVALUATION.md)
- [KV Cache 存储结构及未来错误注入接口说明](docs/KV_CACHE.md)
- [Golden Run 基准实验报告](docs/GOLDEN_RUN.md)
