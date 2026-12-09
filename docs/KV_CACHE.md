# KV Cache 存储结构及未来错误注入接口说明

## 容器、张量轴和容量

Transformers 4.57.6 在本实验中为 GPT-NeoX 和 GPT-2 都返回 `DynamicCache`，每层是 `DynamicLayer`。缓存由各层各一份 K 和 V 构成，逻辑轴为 `[批次, 注意力头, 缓存序列, 每头维度]`。以下为 FP32、批大小 1 的运行时结果，K 和 V 各自具有同样的形状。每层的实际 shape、dtype、stride、device 和字节数记录在运行的 `metrics.json`。 [Transformers DynamicCache 实现](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py#L910)

| 模型 | Prefill 后每层 K/V | Decode 后每层 K/V | 字节/序列/token | 128 token | 192 token |
| --- | --- | --- | ---: | ---: | ---: |
| Pythia-14M | `[1, 4, 128, 32]` | `[1, 4, 192, 32]` | 6,144 | 0.750 MiB | 1.125 MiB |
| DistilGPT2 | `[1, 12, 128, 64]` | `[1, 12, 192, 64]` | 36,864 | 4.500 MiB | 6.750 MiB |

每序列每 token 的逻辑存储量为 $2 \times L \times H \times D$ 乘以每个元素的字节数。批大小与序列长度再线性乘入。FP16 和 BF16 的元素均为 2 字节，运行时容量按实际张量 dtype 计算。该口径只计 K/V 有效元素，显存峰值由 PyTorch 分配统计单独记录。动态拼接的临时张量、模型权重和 CUDA allocator 保留空间各自增加显存开销。

## Prefill、读取和更新

完整 Prompt 由一次 forward 读入，Attention 为每层生成整段 K/V。每次 Decode 接收一个真实 token 和上一轮返回的 `past_key_values`。Transformers 从已有缓存长度确定当前位置，生成新增 K/V 后沿序列轴追加，并返回累积后的 K/V 供当前 query 使用。增量循环检查 Prefill 层数和长度，以及每次 Decode 后长度是否增加 1。初批次还检查所有层的 K/V 序列轴与容器长度一致。 [GPT-NeoX Cache 更新](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gpt_neox/modeling_gpt_neox.py#L166) · [GPT-2 Cache 更新](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gpt2/modeling_gpt2.py#L313)

## 存储故障实验接入

- `CacheView.tensor(layer, kind)` 返回实时 K/V 张量，轴为 `[batch, head, token, head_dim]`。动态追加缓存可能替换底层张量，注入时应重新读取目标层。
- `experiments/kv_faults.py` 使用分块 Prefill，将注入边界放在第 2、64、128 和 144 个输入 token 处理后。每个故障分支从该边界的干净缓存副本开始，后续 Decode 继续逐 token 执行。
- `src/storage_faults.py` 实现原始数据字和 SECDED(22,16) 两种存储格式。故障先进入编码后的存储字，再解码为 BF16 位模式，写回选定 K、V 或注意力输出投影权重。
- `scripts/summarize_kv_faults.py` 在对齐的有效预测位置上汇总 KL 散度、Top-1 改变率及 PPL 相对变化率。正式配置、结果和复跑命令见 [BF16 存储单比特故障实验报告](BF16_KV_FAULTS.md)。
