# PromptCC 模型架构与核心源代码

分析基于作者仓库提交 `082d055974180fb80361b71539cd766dfb29d0e3`。公开论文对应 IEEE TGRS 2023，DOI 为 10.1109/TGRS.2023.3321752。 [论文页](https://ieeexplore.ieee.org/document/10271701)

## 从图像对到视觉前缀

| 阶段 | 核心文件、类、函数 | 数据流 |
| --- | --- | --- |
| 图像预处理 | `datasets.py` / `CaptionDataset.__getitem__`，`caption_beams.py` / `main` | A 为变化前，B 为变化后。CLIP 样式缩放、裁剪、RGB 转换与归一化后形成 `[1,2,3,224,224]` |
| 视觉编码 | `models_CC.py` / `Image_Encoder.forward`，OpenAI CLIP `clip/model.py` / `CLIP.encode_image` 与 `VisionTransformer.forward` | A、B 分别通过同一 ViT-B/32。步长与卷积核均为 32，得到 7×7 的 patch 网格。全局 CLS 投影为 512 维，patch 序列取最后一个视觉 Transformer block 的输出，形状 `[B,49,768]` |
| 变化判别 | `load_clsmodel.py` / `Pretrained_model.Classifier` | 两期 patch 加二维位置编码后在通道轴拼接，加入分类 token，经分类 Transformer 和线性头得到两个 logits。当前函数中虽然计算过差分，实际送入分类 Transformer 的是双时相特征拼接 |
| 内容桥接 | `models_CC.py` / `Image_Encoder.position_embedding_2D_func`、`Siamese_bridge_net`、`forward` | 两路加行列嵌入，经过共享的上下文编码器细化。每期的 token 都拼接差分 `B−A`，经过双特征 Transformer，再加时相嵌入并通过线性层回到 GPT-2 的 768 维 |
| Prompt | `models_CC.py` / `Image_Encoder.changeflag2prompt`、`forward` | 两期各 49 个视觉 token 沿序列轴拼接，再拼接可学习通用 prompt 和基于变化标志选择的原型 prompt。作者默认长度为 `98+5+1=104` |
| 文本头 | `models_CC.py` / `LEVIR_CC_CaptionModel.__init__`、`dual_branch_func` | 作者代码将 GPT-2 自带 LM head 替换为空 Sequential，再由 `lm_head_change` 把 768 维隐藏态投影到 50,257 个词表 logits。类中存在 `lm_head_nochange`，当前提交的 `dual_branch_func` 统一调用 `lm_head_change`，变化标志仍影响视觉原型 prompt |

原版 OpenAI CLIP 只返回全局特征。平台在加载后给视觉实例安装作者要求的双输出适配，patch 使用视觉 Transformer 输出的 `x[:,1:,:]`，全局 CLS 继续使用 `ln_post` 和 `proj`。这一位置和张量形状已与作者截图核对。 [作者说明](https://github.com/Chen-Yang-Liu/PromptCC/issues/3)

## GPT-2 Attention 与自回归

作者 checkpoint 的对象元数据显示 GPT-2 为 12 个 block、每层 12 个头、隐藏维度 768、每头维度 64。核心实现为 Transformers `models/gpt2/modeling_gpt2.py` 的 `GPT2LMHeadModel.forward`、`GPT2Model.forward`、`GPT2Block.forward` 和 `GPT2Attention.forward`。GPT-2 将位置嵌入加到视觉前缀和文本 token 的输入，block 依次应用带残差的 LayerNorm、因果自注意力与 MLP，最后应用 `ln_f`。

每层对归一化隐藏态使用合并投影 `c_attn`，将最后一维三等分得到 Q、K、V。各张量按头重排为 `[beam,head,seq,head_dim]`。每个头对 `QKᵀ/√head_dim` 加因果 mask，softmax 后加权 V。再合并各头并经 `c_proj` 回到隐藏维度。在视觉编码器侧，`models_CC.py/CrossTransformer.cross` 另定义了 Q 来自当前时相、K 和 V 来自差分的交叉注意力。这与当前生成循环使用的 GPT-2 因果自注意力是两条调用路径。图像编码的实际主路径以 `Image_Encoder.forward` 的调用为准。

`caption_beams.py/evaluate` 先以零占位调用图像编码器并取得分类 logits，再把 `argmax` 产生的预测变化标志送入第二次编码。后续每步调用 GPT-2，取最后位置 logits，做 `log_softmax`、累加 beam 分数并选 top-k。根据父 beam 索引重排序列，用 `transformer.wte` 将本步 token 转为嵌入，拼接到原视觉前缀和已有 token。句点 token 结束该 beam，作者代码在 `step > 50` 时终止，最多执行 51 次。最终按序列长度对累积分数归一化，若始终无句点则从未完成 beam 取候选。

**原始 beam search 没有跨步复用 KV Cache。** 每步把当前完整 `inputs_embeds` 传入 GPT-2，既不传入上一步 `past_key_values`，也不保存该字段。发布 checkpoint 的 GPT-2 配置为 `use_cache=True`，单次 forward 可以构造并返回 cache。外部循环只读取 `.logits`，下一步再次计算整个前缀及历史文本。

## 数值类型与验证

`caption_beams.py/evaluate` 将输入双时相图像张量转换为 FP32。作者当前 `Image_Encoder.__init__` 将主 CLIP 转为 FP32，而发布 checkpoint 的主 CLIP 权重元数据记录的是 FP16。全对象加载沿用后者，CLIP `encode_image` 把输入转换为自身权重 dtype，`Image_Encoder.forward` 随后将两期全局及 patch 特征显式转为 FP32。发布文件对象元数据共列出 596,990,350 个去重模型参数，其中 FP32 为 471,154,062 个，FP16 为 125,836,288 个。BPE IDs、位置和父 beam 索引通常是 int64。因果 mask 的存储类型与 score mask 的计算类型由兼容运行时决定。正常运行记录按 dtype 计数、主视觉和 GPT-2 权重 dtype、CUDA 和 TF32 开关。中间 Q/K/V 及 softmax dtype 的逐层实测可用临时只读观测钩子完成。

真实测试图像的首样本钩子记录到 CLIP patch 激活为 FP16，拼接后的视觉提示前缀、GPT-2 第 0 层 QKV 合并投影和 caption logits 均为 FP32。

## 后续改动点

1. 在 `src/inference` 添加独立 cache 解码器。首步送完整视觉前缀，后续只送新增 token，并显式传入 cache。按作者 top-k 的父索引和结束 beam 过滤规则重排每层 K/V。
2. 用 Transformers 4.57.6 的 cache 容器做薄适配，定位 prefill、append、reorder、read。版本切换时单独确认实际的 cache 类型、shape、position id 和 mask 行为。
3. 先对同一 checkpoint 和同一子集做零故障逐步 logits、token ID 和生成文本的匹配，再将 cache 存储适配器连接到 metadata、注入与编解码接口。 [接口设计](EXTENSIONS.md)
