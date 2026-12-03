"""Load the published full-module checkpoint and configure upstream inference."""
from contextlib import contextmanager
from dataclasses import dataclass
import sys
from unittest.mock import patch

from src.models.clip_adapter import expose_patches


@dataclass
class Backend:
    # 将上游推理所需的模型、分词器、预处理和生成函数交给推理层。
    model: object
    tokenizer: object
    transform: object
    evaluate: object
    compatibility: dict


@contextmanager
def activation_dtypes(model):
    """Observe the first activation dtype at representative boundaries."""
    findings = {}
    visual = model.Image_Encoder.clip_model.visual
    projection = model.gpt_decoder.transformer.h[0].attn.c_attn

    # 每个位置只记录第一次调用时的 dtype，避免后续解码步覆盖观测值。

    def observe(module, name, index=None):
        def record(_module, _inputs, output):
            tensor = output if index is None else output[index]
            findings.setdefault(name, str(tensor.dtype))
        return module.register_forward_hook(record)

    hooks = [
        # 视觉模块返回 (全局特征, 图块特征)，视觉编码器的索引 2 是提示前缀。
        observe(visual, "clip_patches", 1),
        observe(model.Image_Encoder, "visual_prompt_prefix", 2),
        observe(projection, "gpt2_layer0_qkv_projection"),
        observe(model.lm_head_change, "caption_logits"),
    ]
    try:
        yield findings
    finally:
        # 即使推理抛出异常，也移除临时钩子，避免影响之后的样本。
        for hook in hooks:
            hook.remove()


def restore_gpt2(module):
    """Rebuild the GPT-2 container for the installed HF version with identical tensors."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config.from_dict(module.config.to_dict())
    config._attn_implementation = "eager"
    # 在 meta 设备上构建模块骨架，加载时直接使用 checkpoint 中的张量。
    with torch.device("meta"):
        restored = GPT2LMHeadModel(config)
    # PromptCC 用外部 lm_head_change 生成词表分数，上游 GPT-2 的输出头为空。
    restored.lm_head = torch.nn.Sequential()
    state = module.state_dict()
    expected = restored.state_dict()
    # 旧版 Transformers 将因果掩码序列化为持久缓冲区。只移除新版不再保存的这两类缓冲区。
    obsolete = {
        key for key in state.keys() - expected.keys()
        if key.endswith((".attn.bias", ".attn.masked_bias"))
    }
    for key in obsolete:
        del state[key]
    restored.load_state_dict(state, strict=True, assign=True)
    # 严格加载其余权重后，为每一层重建当前运行时需要的因果掩码。
    for block in restored.transformer.h:
        attn = block.attn
        length = config.max_position_embeddings
        attn.bias = torch.ones((1, 1, length, length), dtype=torch.bool).tril()
        attn.masked_bias = torch.tensor(-1e4)
    return restored, sorted(obsolete)


def place_active_modules(model, device):
    """Place the fixed author demo's active parameters on device."""
    import torch

    encoder = model.Image_Encoder
    classifier = encoder.classification_module
    # 仅迁移当前作者推理路径使用的子模块，减少显存占用。
    for module in (
        model.gpt_decoder, model.lm_head_change, encoder.clip_model.visual,
        encoder.projection, encoder.concat_projection, encoder.transformer_encoder,
        encoder.trans_encoder_2feat, encoder.w_embedding, encoder.h_embedding,
        encoder.temporal_embedding, classifier.w_embedding, classifier.h_embedding,
        classifier.transformer_encoder_classifier, classifier.classifier_projection,
    ):
        module.to(device)
    # 直接挂在父模块上的独立参数也要迁移，例如可学习的 prompt 和变化原型。
    for parent, names in (
        (encoder, ("class_embedding_A", "class_embedding_B", "prompt", "change_proto", "nochange_proto")),
        (classifier, ("class_embedding_classifier_changeflag",)),
    ):
        for name in names:
            parameter = getattr(parent, name)
            moved = torch.nn.Parameter(parameter.detach().to(device),
                                       requires_grad=parameter.requires_grad)
            setattr(parent, name, moved)


def load_backend(config, root, device):
    import torch
    from transformers import GPT2Tokenizer
    from transformers import modeling_utils
    from transformers.pytorch_utils import Conv1D

    # 加载完整模型对象时，反序列化需要通过保存时的模块名找到对应类。
    sys.path[:0] = [str(root / config["upstream"]), str(root / config["clip_source"])]
    import caption_beams
    import clip.clip as clip_impl
    import load_clsmodel
    import models_CC

    for upstream_module in (caption_beams, load_clsmodel, models_CC):
        # 上游代码通过模块级变量读取设备，三个模块都要与实验配置一致。
        upstream_module.device = device
    torch.backends.cudnn.benchmark = config["cudnn_benchmark"]
    checkpoint_path = root / config["checkpoint"]
    # checkpoint 保存的是完整模型对象，其中 Conv1D 仍指向 Transformers 4.10 的导入位置。
    with patch.object(modeling_utils, "Conv1D", Conv1D, create=True):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False,
                                mmap=config.get("checkpoint_mmap", True))
    model = checkpoint["model_GPT"]
    prefix = model.Image_Encoder
    model.gpt_decoder, obsolete = restore_gpt2(model.gpt_decoder)
    expose_patches(prefix.clip_model.visual)
    transform = clip_impl._transform(int(prefix.clip_model.visual.input_resolution))
    # 分词器使用随实验保存的本地文件，保证参考句和预测共享这套词表。
    tokenizer = GPT2Tokenizer.from_pretrained(root / config["tokenizer"], local_files_only=True)
    del checkpoint
    if device.type == "cuda" and config.get("parameter_placement") == "active_modules":
        place_active_modules(model, device)
    else:
        model.to(device)
    model.eval()
    compatibility = {
        "gpt2_attention": "eager",
        "gpt2_state_loading": "strict",
        "legacy_attention_buffers_regenerated": obsolete,
        "visual_patch_adapter": "src.models.clip_adapter",
        "gpt2_config": {key: getattr(model.gpt_decoder.config, key)
                        for key in ("n_layer", "n_head", "n_embd", "n_positions", "use_cache")},
    }
    return Backend(model, tokenizer, transform, caption_beams.evaluate, compatibility)
