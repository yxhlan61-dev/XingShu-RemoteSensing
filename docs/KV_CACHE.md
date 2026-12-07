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

## 实验接入

- `CacheView.tensor(layer, kind)` 返回当前一层的实时 K 或 V 张量，四个轴保持原布局。保存坐标后应在每个事件中重新取张量，动态追加可能替换底层张量。
- `CacheAddress(layer, kind, head, token, dimension, bit, batch=0)` 用零基索引指定缓存位。 `CacheView.read_bit(address)` 用与原浮点表示等宽的整数视图读取。FP32 位域为符号 31、指数 23–30、尾数 0–22。FP16 分别为 15、10–14、0–9。BF16 分别为 15、7–14、0–6。
- `evaluate_cached(..., hook=...)` 将 `CacheHook` 传给 `incremental`。事件有 `after_prefill`、`before_decode`、`after_decode`，同时提供批内样本 ID 和步号。首个 Decode 编号为 0，Prefill 事件编号为 −1。自然解码实测当前值的读取点为 `before_decode`。
- `StorageLayout` 描述形状、dtype 和字节顺序，`TensorCodec` 约定编码缓冲区的进入和返回方式，`DecodeStatus` 记录检测、纠正和不可纠正计数。事件处理方可用该契约串联存储实验与 Golden Run。
- 注入对照使用 `cache_samples.jsonl` 匹配样本和真实目标。完整 logits 选用 `--save-logits` 落盘，未来可按样本和步计算 KL。

已完成的 BF16 单比特注入及复跑命令见 [BF16 KV Cache 单比特注入实验报告](BF16_KV_FAULTS.md)。
