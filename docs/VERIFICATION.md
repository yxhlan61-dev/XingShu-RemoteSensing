# 本机验证记录

## 源码与资产

- PromptCC 的 Git 提交为 `082d055974180fb80361b71539cd766dfb29d0e3`，完整对象库通过 `git fsck --full`。CLIP 源码为作者依赖指定的 `d50d76daa670286dd6cacf3bcd80b5e4823fc8e1`，LEVIR-CC 数据说明仓库快照为 `ef442261a9bb8bde11cec02d665f41c0baa1539e`。
- 官方数据集 ZIP 字节数为 2,683,666,867，SHA-256 已与 `configs/assets.json` 核对。解压后 A、B 两侧均包含全部 6,815／1,333／1,929 对 train／val／test 标注。数据 ZIP 的原始标注与 PromptCC 标注的样本 ID 和参考描述顺序完全相同，参考文本在去除首尾空白后逐条一致。
- ZIP 还包含未列入标注的 train 775 对、val 105 对、test 206 对。完整测试集按作者标注的 1,929 对定义。
- caption 和分类权重的 SHA-256 均与作者发布值一致。分类 checkpoint 的 138 个状态张量通过当前 `Pretrained_model` 的严格装载检查，caption checkpoint 的 GPT-2 权重通过兼容容器的严格装载检查。
- 评价所用 METEOR 1.5 jar 的 SHA-256 为 `1e57b4c72c0830ebe68558f1c799a624e96cbc1b6045c9f6330e26dcff6eafc2`。

## 环境与修复

- 本机 RTX 4060 Laptop GPU 由 NVIDIA 驱动 577.02 识别，驱动报告 CUDA 兼容版本 12.9，显存总量 8,188 MiB。当前系统默认已有的 PyTorch 为 `2.10.0+cpu`。本项目使用 `.venv`，原环境未安装、卸载或升级包。
- 默认受限网络访问 GitHub 和 Hugging Face 报本地代理连接失败，随后经授权下载。部分长传输报 `curl: (28)` 超时。权重传输使用保留已完成分块和有效尾部字节的续传脚本，文件组装后校验 SHA-256。数据 ZIP 通过可恢复的整文件下载完成。
- 直接启动本机默认 Java 的版本查询出现超时。实际评价使用 PyCharm 附带的 OpenJDK 21.0.8。METEOR 在含中文的路径下自动发现 paraphrase 文件失败，传入作者随源码提供的 `paraphrase-en.gz` 的绝对路径解决。
- 旧版 CLIP 导入 `pkg_resources`，项目固定 setuptools 78.1.0。作者 checkpoint 的 GPT-2 Conv1D pickle 路径已迁移，加载时临时映射到同一类。后续严格恢复 GPT-2 张量，旧版持久化因果 mask 按当前版本重新生成。

## 独立功能检查

- 三项 Python 回归测试通过，覆盖样本顺序和参考保留、获胜 beam token ID 记录、HTML 文本转义和相对图像路径。
- 使用固定 token 序列检查了 BLEU-1/2/3/4、METEOR、ROUGE-L 和 CIDEr 七项作者评价。该检查与真实数据实验分开。
- 正式资源尚在传输时，预检曾因缺少资源失败。失败目录已清理。
- 正式资源就绪后，[预检](../results/资源预检/summary.md) 和 [CPU 单样本兼容性验证](../results/CPU_早期兼容性检查_1对/index.html) 通过。CPU 验证临时读取了机器已有 CPU PyTorch 和另行置于项目目录的 CPU torchvision。后续 CPU 基准和 CUDA 尝试均由项目虚拟环境独立运行。

## Windows CUDA 与 CPU 基准

- 项目虚拟环境中的 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、CUDA runtime 12.8、cuDNN 9.10.2 通过依赖检查。RTX 4060 Laptop GPU 实际完成 32×32 CUDA 矩阵乘法。
- 初次 GPU 单样本 在视觉编码中报告分配失败和 CUDA unknown error。关闭 cuDNN 自动调优的尝试 报 cuBLASLt heuristic 不支持。仅部署推理调用模块 仍发生设备分配失败。失败运行的显存计数只覆盖失败前的操作。
- 另一次 CUDA 进程 加载 CUDA DLL 时报告 `WinError 1455`。同时读取 Windows 内存统计，物理内存约 13.14 GiB 可用，提交额度仅约 0.76 GiB。原样重试、关闭 cuDNN benchmark、避开相关 cuBLASLt 路径以及仅将活动模块放到 GPU 均留下真实运行记录。
- 一次 CPU 推理完成后，Java 在打分阶段遇到内存不足。将模型释放移到评价前，并调整 JVM 堆上限和 GC 配置，复验通过。
- 项目虚拟环境独立执行的 [CPU 1 对](../results/CPU_单样本测试_1对/index.html) 和 [CPU 10 对](../results/CPU_冒烟测试_10对/index.html) 均通过。10 对执行成功率为 100%，平均推理延迟为 9.420 秒。两次实验的首样本 token ID 完全一致。
- CPU 基准结束后，使用 `--device cuda:0 --no-checkpoint-mmap` 完成 [GPU 单样本](../results/GPU_单样本测试_1对/index.html)。样本延迟 1.282 秒，峰值 GPU 已分配 1,560.446 MiB、保留 1,704 MiB。408,577,107 个参数部署在 GPU，188,413,243 个参数保留在 CPU。与 CPU 单样本的生成 token ID 和七项分值一致。

## Golden Run 结果

| 规模 | CPU 平均延迟 | GPU 平均延迟 | 峰值 GPU 已分配 | 峰值 GPU 保留 |
| --- | ---: | ---: | ---: | ---: |
| 1 对 | 8,466.56 ms | 1,281.67 ms | 1,560.45 MiB | 1,704 MiB |
| 10 对 | 9,419.92 ms | 314.80 ms | 1,571.48 MiB | 2,100 MiB |
| 100 对 | 11,378.30 ms | 283.76 ms | 1,574.64 MiB | 2,100 MiB |

两种设备的三个规模均为 100% 执行成功。GPU 100 对的整次运行从日志首行到结束约 55.9 秒。全部 100 对 CPU 与 GPU 的生成文本、token ID 和七项语料分数完全相同。 [GPU 10 对](../results/GPU_冒烟测试_10对/index.html) · [GPU 100 对](../results/GPU_GoldenRun_100对/index.html)

100 对 CPU 基准执行成功率为 100%，平均单对推理时间 11.378 秒。抽样按测试标注文件名升序取前 100，从 `test_000001.png` 至 `test_000110.png`。1、10、100 对实验的所有重叠样本生成 token ID 完全一致。已核验 100 行逐样本记录、每行五条原始参考描述、200 个 HTML 相对图片链接、载入的样本 ID 清单，以及 CSV 与 JSON 的七项分值一致性。 [100 对查看页](../results/CPU_GoldenRun_100对/index.html) · [指标原始值](../results/CPU_GoldenRun_100对/metrics.json)

| 指标 | 原始尺度 |
| --- | ---: |
| BLEU-1 | 0.827040 |
| BLEU-2 | 0.748945 |
| BLEU-3 | 0.688926 |
| BLEU-4 | 0.639805 |
| METEOR | 0.419716 |
| ROUGE-L | 0.765314 |
| CIDEr | 1.446524 |

按 1,929 对乘以 100 对样本的平均推理时间估算，完整测试集的 GPU 模型推理约需 9.1 分钟，CPU 约需 6.10 小时，另加图像读取、预处理、模型加载、评价和报告开销。该估算会受模型生成长度及机器负载影响。以下一节记录后续 GPU 全量实测。CPU 基准的峰值 GPU 字段为 `null`。

## 与原作者完整测试集的对照

本机按文件名顺序取前 100 对，CPU 和 GPU 的输出相同。下表把本机原始分数乘以 100，与论文表 I 的 Prompt-CC (Ours) 行使用同一显示尺度。最后一项在论文中标为 CIDEr-D，在本机文件中记为 CIDEr。

| 指标 | 本机 CPU／GPU 各 100 对 | 原论文全量 1,929 对 | 本机减论文（分） |
| --- | ---: | ---: | ---: |
| BLEU-1 | 82.70 | 83.66 | -0.96 |
| BLEU-2 | 74.89 | 75.73 | -0.84 |
| BLEU-3 | 68.89 | 69.10 | -0.21 |
| BLEU-4 | 63.98 | 63.54 | +0.44 |
| METEOR | 41.97 | 38.82 | +3.15 |
| ROUGE-L | 76.53 | 73.72 | +2.81 |
| CIDEr | 144.65 | 136.44 | +8.21 |

100 对子集中有 61 对标为无变化，完整测试集有 965 对无变化、964 对有变化。样本构成和数量都会影响文本评分。这些差值用于了解分数的大致位置；要检验全量复现程度，需要在本机跑完同一批 1,929 对。GPU 全量实测结果见下节。

[原论文表 I（第 8 页）](https://d197for5662m48.cloudfront.net/documents/publicationstatus/170655/preprint_pdf/b1ef732043e6f414fcfeefb5d6d95162.pdf#page=8)

## GPU 完整测试集与原论文对比

按论文保留两位小数的精度，七项文本指标有 1 项与表 I 相同。综合分为 77.84，论文为 78.13。

RTX 4060 Laptop GPU 完成 1,929/1,929 对，平均推理延迟 270.03 ms，峰值已分配显存 1577.10 MiB，峰值保留显存 2240.00 MiB。日志从启动到最后一条记录共 649.3 秒。

| 指标 | 本机前 100 对 | 本机全量 1,929 对 | 原论文 1,929 对 | 全量减论文 |
| --- | ---: | ---: | ---: | ---: |
| BLEU-1 | 82.70 | 84.00 | 83.66 | +0.34 |
| BLEU-2 | 74.89 | 76.18 | 75.73 | +0.45 |
| BLEU-3 | 68.89 | 69.37 | 69.10 | +0.27 |
| BLEU-4 | 63.98 | 63.49 | 63.54 | -0.05 |
| METEOR | 41.97 | 38.61 | 38.82 | -0.21 |
| ROUGE-L | 76.53 | 73.72 | 73.72 | +0.00 |
| CIDEr | 144.65 | 135.52 | 136.44 | -0.92 |
| 综合分 | 81.78 | 77.84 | 78.13 | -0.29 |

各项分数按论文尺度列示（原始值乘 100）。综合分取 BLEU-4、METEOR、ROUGE-L、CIDEr 的算术平均。比较覆盖公开权重在 LEVIR-CC 测试集上的描述质量。本次没有重新训练模型或重跑论文中的其他方法。

已核对完整标注与预测编号一一对应、每对五条参考描述、3,858 个图像链接、CSV 与 JSON 分数。前 100 对与前次 CPU、GPU 基准的生成文本和 token ID 均逐条相同。

[PromptCC 原论文表 I 和公式 13](https://d197for5662m48.cloudfront.net/documents/publicationstatus/170655/preprint_pdf/b1ef732043e6f414fcfeefb5d6d95162.pdf#page=8)

[全量实验查看页](../results/GPU_GoldenRun_全量1929对/index.html)
