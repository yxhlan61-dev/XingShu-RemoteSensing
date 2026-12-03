# KV Cache 故障注入与容错编码接口设计

第一阶段在 `src/fault_injection/` 和 `src/codecs/` 预留 `FaultInjector`、`TensorCodec` 两个 Python Protocol 及对应输入输出类型。目前实现的 `golden` 模式直接执行作者 beam search。未来引入 cache 解码方式后，评价仍消费相同的 `predictions.jsonl` 行协议。

| 扩展点 | 建议接口 | 职责 |
| --- | --- | --- |
| 生成后端 | `describe(pair_tensor, decode_config) -> (caption, token_ids)` | 保持视觉编码、终止 token、beam 排序和输出 ID 约定 |
| KV 存储 | `append(layer, kind, positions, tensor)`、`read(layer, kind)`、`reorder(parent_indices)` | 维护样本内状态与逻辑 beam 映射，分别标识 key 与 value |
| 故障模型 | `plan(event, seed) -> fault_specs`、`apply(buffer, fault_specs) -> (buffer, records)` | 按明确的注入时机、张量坐标和位位置构造可重放事件 |
| 容错编码 | `encode(tensor, layout) -> encoded_buffer`、`decode(encoded_buffer, layout) -> (tensor, status)` | 提供独立编码、解码和错误状态，测量保护元数据与延迟开销 |
| 语义评价 | `score(predictions, annotations, rubric) -> metrics` | 基于经过评审的真值和规则评价变化语义与地物类别 |

`event` 至少包含 run ID、样本 ID、层号、K/V、阶段、生成步、逻辑 beam ID、shape、dtype 和设备。故障记录增加 seed、存储布局和实际位号；需要明确单次或持续、是否同一位置重复命中，以及发生于编码前、编码后或解码前。位编号必须与 dtype、字节序、物理或逻辑布局共同记录。保护状态应记录检测、纠正和不可纠正事件。

每个样本重置 cache、编解码状态和随机流。权重实验用独立权重副本或隔离进程，并校验 Golden Run 的 checkpoint 哈希。先建立 cache 模式的零故障基线，再比较原始重新计算模式、cache 模式、故障模式和容错模式。建议后续保留两类主输出：任务质量变化及性能、显存、编码冗余开销。相同样本、seed、逻辑位布局和评价口径用于配对比较。
