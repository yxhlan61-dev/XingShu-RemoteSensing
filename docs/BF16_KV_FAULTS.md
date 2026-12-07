# BF16 KV Cache 单比特注入实验报告

## 结论

**优先保护 BF16 的 bit 14（最高指数位）。** 在 Pythia-14M 的 2,304 次逐位筛查中，90 次试验出现 NaN/Inf 输出，全部集中在 bit 14。换到独立的 test 样本后，两种模型都复现了该位的高敏感性。同一 K/V 元素上的 bit 0 和 bit 15 对照，在本轮复核中均未出现 NaN/Inf 输出。

**第 5 层 V 的 bit 14 有两种后果。** Pythia-14M 的 100 次注入中，有 93 次至少一处输出出现 NaN/Inf。仍能正常打分的位置中，87.54% 的首选 token 发生改变。DistilGPT2 对应为 24 次和 88.75%。两模型在这组条件下都有明显任务损失，但表现为数值异常和有效预测退化的比例不同。

## 实验怎么做

模型先读入 128 个真实 token，建立 BF16 KV Cache。在第 1 步 Decode 读取缓存前，翻转一个元素中的一个 bit。之后继续输入相同的 64 个真实 token。每次注入都从独立的干净缓存开始，缓存中的错误不主动恢复，也不重复翻转。

无故障组和注入组使用相同的模型、精度、批次形状、窗口和目标 token。筛查时，同一个窗口在每个层和 K/V 组合下抽一个元素，再用同一地址分别试 16 个 bit。复核时，在同一层和 K/V 内，指数位、符号位和尾数对照也使用同一元素。批大小为 16，末批用重复输入补齐，补齐序列不计入统计。批内每条序列有自己的缓存和注入地址。原始记录保存缓存坐标、注入前后 16 位字、无故障及有故障的逐步结果。

| 阶段 | 样本与条件 | 有效试验数 |
| --- | --- | ---: |
| 冒烟 | 两模型各 2 个 validation 窗口，层 0 的 K/V，bit 0、14、15 | 24 |
| 逐位筛查 | Pythia-14M，12 个 validation 窗口 × 6 层 × K/V × 16 位 | 2,304 |
| 正式复核 | 两模型各 100 个 test 窗口，每个窗口 6 个冻结条件 | 1,200 |

共完成 **3,528 次实际注入**。两模型正式组各有 6,400 个无故障目标 token，Top-1 基线分别是 **24.17%** 和 **30.44%**。各阶段首批的无操作 hook 与无故障 logits 的 SHA-256 一致，KV Cache 从 128 增到 192 个 token。注入后回读整数位模式，逐试验验证异或结果恰好为指定的单 bit 掩码。

运行环境为 RTX 4060 Laptop GPU、PyTorch 2.10.0+cu128、Transformers 4.57.6。数据使用 WikiText-2-Raw。窗口种子为 `42`，故障地址种子为 `20261207`。筛查结束后，分别在 K 和 V 的指数位条件中按异常试验数、正确变错数、平均 NLL 增量排序，选出 **层 1 K 的 bit 14** 和 **层 5 V 的 bit 14**，再配上各自的 bit 0 和 bit 15。层号从 0 开始。

## 正式复核结果

- **异常试验**指一次注入影响的 64 步中，至少一步存在 NaN/Inf logit。每行分母为 100 次注入。
- **Top-1 改变率**比较两组首选 token 是否相同。猜错变成另一种猜错，也计为预测改变。
- **错误率净增**用「正确变错数减错误变对数」除以有效 token 对数。**ΔNLL**衡量真实 token 的预测概率下降程度，正值表示注入后更难猜中。
- 某一步出现 NaN/Inf 时，将该步记为无效。后三列只统计有效 token 对，需与异常试验数一起解读。

| 模型 | 层 / 张量 / 位 | 异常试验 | 有效 token 对 | Top-1 改变率 | 错误率净增（百分点） | ΔNLL（nats/token） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pythia-14M | 1 / K / 0 | 0 / 100 | 6,400 | 0.75% | +0.02 | +0.00065 |
| Pythia-14M | 1 / K / **14** | **40 / 100** | 4,008 | **11.33%** | +0.55 | +0.07489 |
| Pythia-14M | 1 / K / 15 | 0 / 100 | 6,400 | 4.80% | +0.03 | +0.00918 |
| Pythia-14M | 5 / V / 0 | 0 / 100 | 6,400 | 0.00% | 0.00 | +0.00000 |
| Pythia-14M | 5 / V / **14** | **93 / 100** | 1,966 | **87.54%** | **+22.18** | **+7.60436** |
| Pythia-14M | 5 / V / 15 | 0 / 100 | 6,400 | 0.03% | 0.00 | −0.00006 |
| DistilGPT2 | 1 / K / 0 | 0 / 100 | 6,400 | 1.34% | −0.06 | −0.00010 |
| DistilGPT2 | 1 / K / **14** | **38 / 100** | 4,207 | **7.75%** | +0.31 | +0.02946 |
| DistilGPT2 | 1 / K / 15 | 0 / 100 | 6,400 | 3.25% | −0.13 | −0.00076 |
| DistilGPT2 | 5 / V / 0 | 0 / 100 | 6,400 | 0.03% | 0.00 | +0.00003 |
| DistilGPT2 | 5 / V / **14** | **24 / 100** | 4,864 | **88.75%** | **+27.06** | **+3.73929** |
| DistilGPT2 | 5 / V / 15 | 0 / 100 | 6,400 | 1.22% | +0.05 | −0.00082 |

以 **Pythia 层 5 V 的 bit 14** 为例，6,400 个配对目标中，4,434 个因非有限输出无法打分。剩下 1,966 个中，有 436 个由正确变错，0 个由错误变对，所以错误率净增是 `436 / 1966 = 22.18` 个百分点。用 2,000 次按窗口重采样估计，Pythia 这一组的 95% 区间约为 **19.30–25.16 个百分点**，DistilGPT2 为 **24.56–29.52 个百分点**。区间描述的是有效 token 对上的净增量，附带的异常步数单独报告。

![逐位筛查热图和两模型 Decode 传播曲线](bf16-kv-faults.png)

上排热图越亮，表示翻转该位后，仍可打分的位置越常改变首选 token。灰色 N/A 表示该条件没有可打分的位置。下排比较第 1 到第 64 步的传播。到第 64 步，层 5 V 的 bit 14 在 Pythia 和 DistilGPT2 可打分的位置上，仍分别有 **85.29%（29/34）** 和 **86.84%（66/76）** 的首选 token 改变。

## 为什么最高指数位值得优先保护

BF16 的 bit 0–6 是尾数，7–14 是指数，15 是符号。以原值 `1.0` 为例，BF16 位模式为 `0x3f80`，翻 bit 14 后变成 `0x7f80`，即正无穷。还有一些值翻完仍是有限数，但幅值会大幅变化。Pythia 的层 5 V 就出现了这种情况：100 次注入后，被翻转的缓存元素仍是有限值，但 93 次试验的输出已有 NaN/Inf。**只检查缓存元素本身是否为 NaN/Inf，会漏掉这组异常。**

同一位的翻转方向也重要。两模型的 test 复核中，四组 bit 14 出现的输出异常都来自 `0 → 1` 翻转。按位分配保护强度时，可以先比较「优先保护 bit 14」与「相同冗余预算下均匀保护」。当前数据覆盖一次单点注入、固定的 Decode 时刻，以及指定的 K/V 层位组合。其他时刻、多比特故障、不同缓存位置和实际辐照故障率需要相应的后续实验。层 5 V 是本次筛查和复核的重点条件，这两组结果也还不足以给所有层建立通用排序。

## 复跑与查看原始记录

在项目根目录运行以下 PowerShell 命令。输出目录须尚未存在。

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = 'results/bf16-faults-replay'
foreach ($modelName in 'pythia-14m', 'distilgpt2') {
    & $python -m experiments.kv_faults --stage smoke --model $modelName --output "$run/smoke-$modelName"
    if ($LASTEXITCODE) { throw "Smoke failed for $modelName" }
}
& $python -m experiments.kv_faults --stage screen --model pythia-14m --output "$run/screen"
if ($LASTEXITCODE) { throw 'Screen failed' }
& $python -m scripts.summarize_kv_faults "$run/screen" --freeze "$run/conditions.json"
if ($LASTEXITCODE) { throw 'Condition selection failed' }
foreach ($modelName in 'pythia-14m', 'distilgpt2') {
    $output = "$run/confirm-$modelName"
    & $python -m experiments.kv_faults --stage confirm --model $modelName --conditions "$run/conditions.json" --output $output
    if ($LASTEXITCODE) { throw "Confirmation failed for $modelName" }
    & $python -m scripts.summarize_kv_faults $output
    if ($LASTEXITCODE) { throw "Summary failed for $modelName" }
}
& $python -m scripts.summarize_kv_faults "$run/screen" --figure "$run/overview.png" --confirm-summaries "$run/confirm-pythia-14m/summary.json" "$run/confirm-distilgpt2/summary.json"
```

本次原始记录位于项目的 `results/bf16-faults/`。每个运行目录内，`baseline.jsonl` 保存目标和无故障预测，`trials.jsonl` 保存地址、位模式和故障预测，两者用 `(block, lane)` 配对。`control.json` 保存冒烟校验指纹和缓存布局，`summary.json` 保存全部条件、逐步曲线数据和区间。仓库包含[注入入口](../experiments/kv_faults.py)、[汇总脚本](../scripts/summarize_kv_faults.py)及本报告图表。
