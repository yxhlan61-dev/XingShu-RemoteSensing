# WikiText 数据集与任务评价机制

## 数据与目标对齐

使用 `Salesforce/wikitext` 的 `wikitext-2-raw-v1`，固定修订版 `b08601e04326c79dfdd32d625aee71d232d685c3`。本地保存 train（36,718 行）、validation（3,760 行）、test（4,358 行）原始 Parquet。读取同一 split 的有序 `text` 列，并用双换行连接各行。空行、行内换行、空格和 Unicode 字符均保留。两模型分别使用自身的 byte-level BPE，并关闭自动添加特殊标记。 [WikiText 数据说明](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

模型在输入位置 $t$ 输出对真实 token $x_{t+1}$ 的预测。完整评估使用长度最多 1,024、步长 512 的因果滑窗。首窗评价位置 1 到首窗末尾之后的一个 token，后续窗口只评价新覆盖目标，位置 0 无左侧上下文。运行后检查目标数量为语料 token 数减一，并核查字节覆盖。窗口协议与上下文长度共同决定 PPL，论文或模型卡中的结果需按其分词、文本拼接、窗口与步长理解。 [Transformers 困惑度说明](https://huggingface.co/docs/transformers/en/perplexity)

固定样本使用 `random.Random(seed).sample` 从各模型已分词流中无放回抽取起点。不同起点的窗口可能重叠，统计单位为各样本的预测事件。每次传入一个真实 token 的 Decode 才产生一个计分目标。以零基位置为例，128-token Prefill 读取 0–127。64 次 Decode 读取 128–191，评分目标为 129–192。并行对照输入 0–191，取预测同一批目标的 64 个 logits。结果保存每条样本的 token 与字节边界。

## 指标和 BPB

设 $N$ 为目标数，$S$ 为所有目标的负对数概率之和，$B$ 为这些目标覆盖的原始 UTF-8 字节数。NLL 与 PPL 使用自然对数。

| 指标 | 计算 |
| --- | --- |
| Top-1 accuracy | Top-1 命中数 / $N$ |
| Top-5 accuracy | Top-5 命中数 / $N$ |
| NLL | $S/N$，单位 nats/token |
| PPL | $\exp(S/N)$ |
| BPB | $S/(B \ln 2)$，单位 bits/byte |

每个常规 BPE token 通过 GPT-2 字节映射还原其原始字节，包括只覆盖 UTF-8 字符一部分的 token。NeoX 的连续空白 AddedToken 使用自身的原始 UTF-8 字节。程序校验所有 token 的字节拼接与原文完全一致，然后建立前缀字节偏移。BPB 的分母按目标的半开区间计算，包含其中的空白和换行。Prefill 和滑窗重叠的纯上下文不进入分母。Pythia 的 logits 按模型完整输出词表计算，词表中留出的填充 ID 也参与 softmax 归一化。

两个模型的分词边界、token 总数和固定样本位置各自确定。容错实验以同一模型、分词器、样本位置及数值配置的 Golden Run 为配对参考。所需函数在 [指标模块](../src/metrics.py)，包括逐目标 `KL(golden ‖ measured)`、Top-1 改变比例、PPL 绝对和相对变化、NaN/Inf 元素比例。使用 `--save-logits` 可保存用于 KL 比较的完整逐目标分布。
