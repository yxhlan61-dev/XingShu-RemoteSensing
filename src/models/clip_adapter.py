"""Expose CLIP patch features to the upstream captioning encoder."""
import types


def forward_with_patches(self, image):
    import torch

    # 用 CLIP 的卷积划分图块，再把空间网格展平为图块序列。
    x = self.conv1(image)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    # 将代表整图的 CLS token 放在序列首位，并加入位置编码。
    cls = self.class_embedding.to(x.dtype) + x.new_zeros((x.size(0), 1, x.size(-1)))
    x = torch.cat((cls, x), dim=1)
    x = self.ln_pre(x + self.positional_embedding.to(x.dtype))
    x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
    # 保留最后一层的所有图块特征，同时沿用原版 CLIP 的 CLS 归一化和投影。
    patches = x[:, 1:, :]
    cls = self.ln_post(x[:, 0, :])
    if self.proj is not None:
        cls = cls @ self.proj
    return cls, patches


def expose_patches(visual):
    # 只替换当前模型实例的 forward，供 PromptCC 比较两期图像的局部变化。
    visual.forward = types.MethodType(forward_with_patches, visual)
