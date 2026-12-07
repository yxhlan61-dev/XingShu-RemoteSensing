# Golden Run 基准实验报告

实测日期 2026 年 12 月 7 日，中国标准时间。

## 设备、资产和方案

两套实验使用 NVIDIA GeForce RTX 4060 Laptop GPU、Python 3.14.0、PyTorch 2.10.0+cu128、CUDA runtime 12.8、Transformers 4.57.6，NVIDIA 驱动为 577.02。正式运行使用 FP32 和 SDPA，PyTorch CUDA matmul 使用 IEEE 精度。运行在 Hugging Face 离线模式下读取项目本地资产。

- Pythia-14M 修订版 `f1545025bb394553a7f4e547db0874886f05ef9c`
- DistilGPT2 修订版 `2290a62682d06624634c1f46a6ad5be0f47f38aa`
- WikiText-2-Raw `wikitext-2-raw-v1` 修订版 `b08601e04326c79dfdd32d625aee71d232d685c3`

全量评估使用 1,024 token 上下文、512 token 步长和批大小 1。增量评估按种子 42 为每个模型抽取 100 个起点，每条样本 Prefill 128 token，然后对 64 个真实输入执行单 token Decode。每个模型分别评估 6,400 个缓存目标。并行数值对照逐条复用这批样本的输入和目标。全量滑窗和固定样本的 PPL 各自在本身的目标范围内汇总。

## 基础任务表现

### WikiText-2-Raw 完整 test

| 模型 | 有效目标 token | 目标 UTF-8 字节 | NLL (nats/token) | PPL | BPB | Top-1 | Top-5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-14M | 288,729 | 1,296,368 | 4.551351 | 94.7603 | 1.462436 | 28.5444% | 45.9015% |
| DistilGPT2 | 287,643 | 1,296,368 | 3.677840 | 39.5609 | 1.177316 | 34.9993% | 56.6463% |

### 固定样本 KV Cache 模式

| 模型 | 有效目标 token | 目标 UTF-8 字节 | NLL (nats/token) | PPL | BPB | Top-1 | Top-5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-14M | 6,400 | 27,953 | 4.899173 | 134.1787 | 1.618262 | 25.5781% | 41.3281% |
| DistilGPT2 | 6,400 | 28,353 | 4.065304 | 58.2826 | 1.323880 | 30.5000% | 51.7656% |

两模型的 Top-k、NLL、PPL 和 BPB 均使用各自分词器定义的目标。全量 BPB 的分母对应实际评分的原始 UTF-8 字节区间。固定样本为各自 token 流上的位置。后续容错实验分别与同模型的 Golden Run 配对。

## 速度、显存和缓存容量

| 模型 | 全量 forward (s) | 全量目标 token/s | Prefill (s) | Decode (s) | Decode token/s | 全量峰值已分配显存 (MiB) | 缓存峰值已分配显存 (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-14M | 24.465 | 11,801.6 | 1.673 | 81.198 | 78.8 | 703.35 | 88.48 |
| DistilGPT2 | 20.940 | 13,736.8 | 1.018 | 47.550 | 134.6 | 967.37 | 359.67 |

耗时为主运行中同步 CUDA 后的墙钟测量。Prefill 和 Decode 是 100 个批次的累计时间，Decode 包含逐步 forward、K/V 追加及循环开销。并行计时仅累计窗口 forward。耗时排除分词、结果写入和评估分数计算。缓存显存峰值取增量阶段的 PyTorch 最大已分配值。allocator 保留显存在原始 JSON 中同时记录，可能包含先前模式保留的空间。

| 模型 | Prefill K/V 形状 | Decode 后 K/V 形状 | 每序列每 token (字节) | Prefill (MiB) | Decode 后 (MiB) |
| --- | --- | --- | --- | --- | --- |
| Pythia-14M | `[1, 4, 128, 32]` | `[1, 4, 192, 32]` | 6,144 | 0.750 | 1.125 |
| DistilGPT2 | `[1, 12, 128, 64]` | `[1, 12, 192, 64]` | 36,864 | 4.500 | 6.750 |

两套模型都实测为 DynamicCache / DynamicLayer，K、V 均为 FP32。表内容量按六层 K/V 有效张量的字节数相加，增长图以实测每 token 容量推算，并标出实测的 128 和 192 token 容量。

## 并行与缓存的一致性

| 模型 | 目标数 | logits 元素数 | Top-1 一致数 | 最大 logits 绝对差 | 平均 logits 绝对差 | 最大目标 NLL 绝对差 | 越限元素 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-14M | 6,400 | 321,945,600 | 6,399 | 1.670e-02 | 2.320e-04 | 3.030e-03 | 0 |
| DistilGPT2 | 6,400 | 321,644,800 | 6,400 | 2.422e-04 | 1.585e-05 | 6.151e-05 | 0 |

FP32 正式实验使用逐元素判据 `|缓存 − 并行| ≤ atol + rtol × |并行|`，相对容差都为 1e−4，Pythia-14M 的绝对容差为 0.05，DistilGPT2 为 0.001。阈值在完整测试运行前根据独立 validation 划分的 20 个固定样本确定。两次正式运行均按同一阈值检查，指标记录保留逐元素越限数和实际误差。 [Pythia 校准](../results/calibration-pythia-14m-fp32/metrics.json) · [DistilGPT2 校准](../results/calibration-distilgpt2-fp32/metrics.json)

Pythia-14M 在样本 91 的第 49 步出现一次 Top-1 分歧（均为零基索引）。并行和增量模式的胜出 logit 分别领先 7.629e-05 和 8.011e-05，两条推理路径各选中了不同候选。 [逐候选 logits](../results/golden-comparison/top1_disagreements.json)

### 初始排查和低精度运行

首次 Pythia 冒烟测试触发 NeoX 连续空白 AddedToken 的字节映射错误。修正后，各 split 按完整 token 流逐字节校验原始文本。初始 FP32 的绝对和相对容差均使用 1e−4，冒烟对照超过该阈值。检查了 SDPA、eager 和 SDPA math 路径，Pythia 的差异均可复现。在 CPU 上用同一批 4 个 validation 样本对照时，Pythia 的最大 logits 差由 FP32 的 1.689e-02 降到 FP64 的 2.420e-11，两种精度均为 256/256 个 Top-1 一致。这支持将主要差异归因于分批矩阵运算及后续层放大的有限精度舍入。

| 模型 | validation 精度 | 最大 logits 绝对差 | 最大目标 NLL 绝对差 | Top-1 一致率 | NaN/Inf 元素 | 缓存字节/序列/token |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-14M | FP32 | 1.944e-02 | 2.166e-03 | 100.0000% | 0 | 6,144 |
| Pythia-14M | FP16 | 1.408e+00 | 4.608e-01 | 99.4531% | 0 | 3,072 |
| Pythia-14M | BF16 | 9.023e+00 | 1.339e+00 | 95.8594% | 0 | 3,072 |
| DistilGPT2 | FP32 | 2.098e-04 | 3.719e-05 | 100.0000% | 0 | 36,864 |
| DistilGPT2 | FP16 | 4.062e-01 | 6.881e-02 | 98.8281% | 0 | 18,432 |
| DistilGPT2 | BF16 | 2.500e+00 | 5.117e-01 | 94.6094% | 0 | 18,432 |

FP16 和 BF16 在两套模型上均完成 1,280 个 validation 目标的推理，缓存容量为 FP32 的一半。表中的误差反映同一精度下并行和增量两条路径的差异。尤其是 Pythia 的 BF16 同上下文一致性低于 FP32，后续按精度、模型和推理路径分别建立故障对照。

## 复验与原始记录

- Pythia-14M 在两次独立进程运行中的任务指标完全一致。逐窗 NLL 和 Top-5 指纹、逐样本目标及预测、增量 logits SHA-256 与汇总评价逐项匹配。计时和显存性能字段独立记录。 [主运行](../results/golden-pythia/metrics.json) · [复验运行](../results/golden-pythia-repeat/metrics.json) · [逐项复验 JSON](../results/check-pythia.json)
- DistilGPT2 在两次独立进程运行中的任务指标完全一致。逐窗 NLL 和 Top-5 指纹、逐样本目标及预测、增量 logits SHA-256 与汇总评价逐项匹配。计时和显存性能字段独立记录。 [主运行](../results/golden-distilgpt2/metrics.json) · [复验运行](../results/golden-distilgpt2-repeat/metrics.json) · [逐项复验 JSON](../results/check-distilgpt2.json)

Pythia-14M 两次 Decode 吞吐量分别为 78.8 和 84.9 token/s。DistilGPT2 两次 Decode 吞吐量分别为 134.6 和 48.8 token/s。两模型的吞吐排序在复验中发生变化。速度表与图使用第一次正式运行的实测值。

- CUDA 冒烟另以批大小 2 运行 3 个固定样本，并验证最后一个批次的处理和逐样本 safetensors 落盘。 [Pythia-14M](../results/cuda-smoke-pythia/metrics.json) · [DistilGPT2](../results/cuda-smoke-distilgpt2/metrics.json)
- 隐藏 CUDA 后，auto 模式实测回退至 CPU。离线资源校验和六个当前基线单元测试通过。 [CPU 回退冒烟](../results/cpu-fallback-smoke/metrics.json) · [Pythia CPU 精度诊断](../results/pythia-cpu-precision-diagnostic.json)

DistilGPT2 权重首次整文件请求进展缓慢，改用并行断点续传后完成，组装件的 SHA-256 与发行文件匹配。PromptCC 历史源码和本地结果移入归档，3 项原回归测试通过，两个全量历史 HTML 的 7,716 个图像引用可读取。

## 图表

- [基础任务性能](../results/golden-comparison/task_performance.pdf)
- [推理速度](../results/golden-comparison/inference_speed.pdf)
- [KV Cache 存储开销](../results/golden-comparison/kv_cache_storage.pdf)
- [KV Cache 容量随序列长度增长](../results/golden-comparison/kv_cache_growth.pdf)
- [并行与增量数值一致性](../results/golden-comparison/parallel_cache_consistency.pdf)
- [跨模型汇总 CSV](../results/golden-comparison/comparison.csv)
