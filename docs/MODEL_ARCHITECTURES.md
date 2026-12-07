# Pythia-14M 与 DistilGPT2 模型架构分析

两个模型均采用 6 层因果自注意力，输出下一 token 的词表 logits。参数量从加载后的 `model.parameters()` 计数，GPT-2 的共享输入和输出词嵌入只计一次。最大上下文长度来自发行配置。模型标识和修订版保存在每次实验的 `metrics.json`。

| 项目 | Pythia-14M | DistilGPT2 |
| --- | ---: | ---: |
| Transformers 模型类 | GPTNeoXForCausalLM | GPT2LMHeadModel |
| Transformer 层数 | 6 | 6 |
| 参数量 | 14,067,712 | 81,912,576 |
| 隐藏维度 | 128 | 768 |
| FFN 中间维度 | 512 | 3,072 |
| Attention 头数 | 4 | 12 |
| 每头维度 | 32 | 64 |
| 模型输出词表维度 | 50,304 | 50,257 |
| 分词器词表大小 | 50,277 | 50,257 |
| 最大上下文 | 2,048 | 1,024 |
| 输出头与输入嵌入 | 独立权重 | 权重共享 |
| 位置编码 | RoPE，作用于每头 Q/K 的前 8 维 | 可学习绝对位置嵌入，输入时与 token 嵌入相加 |

Pythia 使用 `step143000` 最终检查点，权重文件的 SHA-256 与该仓库主分支的发行权重一致。DistilGPT2 使用固定版本的发行权重。两者的配置、分词器和单份完整 PyTorch safetensors 权重均保存于项目本地。Pythia 的发行权重为 FP16，FP32 基准将该权重转换到 FP32 后推理。DistilGPT2 的发行权重为 FP32。 [Pythia-14M 模型卡](https://huggingface.co/EleutherAI/pythia-14m) · [DistilGPT2 模型卡](https://huggingface.co/distilbert/distilgpt2)

## 残差连接和 LayerNorm

记第 $l$ 层输入为 $x$。Pythia 的 Attention 和 FFN 各自归一化同一个 $x$，然后合并两路输出。

```text
a = Attention(LN_input(x))
m = FFN(LN_post_attention(x))
y = x + a + m
```

`LN_post_attention` 是源码中的名称。并行残差分支读取该层原始输入。最后一个 block 之后施加 `final_layer_norm`，再由 `embed_out` 输出 logits。 [Transformers 4.57.6 GPT-NeoX 实现](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gpt_neox/modeling_gpt_neox.py#L197)

DistilGPT2 的 Attention 残差更新先形成中间状态，FFN 对该状态归一化并计算第二次残差更新：

```text
u = x + Attention(LN_1(x))
y = u + FFN(LN_2(u))
```

最后一个 block 之后施加 `ln_f`，再由共享嵌入权重的 `lm_head` 输出 logits。两种路径的残差拓扑、维度、位置编码和权重均随模型而变化。后续研究残差连接与故障传播的关系时，采用同一模型的注入试验与该模型 Golden Run 配对。 [Transformers 4.57.6 GPT-2 实现](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gpt2/modeling_gpt2.py#L381)

## 从投影到缓存

GPT-NeoX 对 Q/K 应用局部 RoPE 后，将旋转后的 K 与 V 交给缓存。GPT-2 将绝对位置嵌入加入输入隐藏态，由该隐藏态生成各层 Q/K/V，直接缓存投影后的 K 和 V。两者都从缓存返回的完整 K/V 序列计算当前 query 的因果注意力。缓存的运行时张量及容量见 [KV Cache 实验接口](KV_CACHE.md)。
