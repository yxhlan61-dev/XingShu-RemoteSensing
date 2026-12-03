# 星枢智算 · 遥感图像变化描述

给模型看同一地点在两个时间拍摄的卫星图，它会用一句英文描述发生了什么。比如，它可能回答 “the scene is the same as before”（场景与之前相同）。LEVIR-CC 为每对图提供五条人工描述，程序用这些参考描述给模型的回答打分。

我们用北航 LEVIR 团队训练好的 PromptCC 做正常推理。先记录模型在没有故障时会说什么，以后模拟存储出错时，就能对同一张图逐词比较。这份正常输出就是 **Golden Run**。[原模型与论文入口](https://github.com/Chen-Yang-Liu/PromptCC) · [作者权重](https://huggingface.co/lcybuaa/PromptCC) · [数据集介绍](https://github.com/Chen-Yang-Liu/LEVIR-CC-Dataset)

## 第一次使用，先跑通一对图

下面使用 Windows PowerShell。准备好 Git、64 位 Python 3.14、Java 和可用的 NVIDIA 驱动。团队实测环境是 Python 3.14.0、Java 21 和 RTX 4060 Laptop。下载前先选空间充足的磁盘，仅主权重和数据压缩包合计就约 6 GB，还要存放解压后的图像、依赖和下载临时文件。

### 1. 下载项目，创建自己的 Python 环境

先在希望存放项目的目录打开 PowerShell，依次执行：

```powershell
git clone https://github.com/yxhlan61-dev/XingShu-RemoteSensing.git
cd XingShu-RemoteSensing
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
java -version
```

最后的 Python 检查应显示 CUDA 可用（True）。若 Java 命令无法运行，请将本机 JDK 的 bin 目录加入 PATH。Java 用来计算 METEOR 指标。requirements.txt 记录安装依赖，requirements.lock.txt 保存团队实测版本。

### 2. 准备模型源码、权重和图像

以下命令在项目根目录执行。首次安装先取回作者源码、GPT-2 分词文件和评分工具。固定版本是为了让组员使用同一份模型代码。

```powershell
git clone https://github.com/Chen-Yang-Liu/PromptCC third_party/PromptCC
git -C third_party/PromptCC checkout --detach 082d055974180fb80361b71539cd766dfb29d0e3
curl.exe -fL https://codeload.github.com/openai/CLIP/zip/d50d76daa670286dd6cacf3bcd80b5e4823fc8e1 -o third_party/CLIP-author.zip
.\.venv\Scripts\python.exe -m zipfile -e third_party/CLIP-author.zip third_party
New-Item -ItemType Directory -Force checkpoints/evaluation,checkpoints/gpt2-tokenizer
curl.exe -fL https://raw.githubusercontent.com/salaniz/pycocoevalcap/master/meteor/meteor-1.5.jar -o checkpoints/evaluation/meteor-1.5.jar
$revision = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
foreach ($file in 'vocab.json','merges.txt','tokenizer_config.json') {
    curl.exe -fL "https://huggingface.co/openai-community/gpt2/resolve/$revision/$file" -o "checkpoints/gpt2-tokenizer/$file"
}
```

接下来下载主模型和数据。脚本会核对文件大小和 SHA-256（文件内容的校验值），并将图像解压到配置指定的位置。

```powershell
.\.venv\Scripts\python.exe -m experiments.assets caption
.\.venv\Scripts\python.exe -m experiments.assets dataset --extract
```

主模型已经包含运行所需的分类分支。要单独研究分类权重时，可再执行 `.\.venv\Scripts\python.exe -m experiments.assets classification`。各资源的下载地址、版本和校验值在 [资源清单](configs/assets.json)。

### 3. 检查文件并运行第一个样本

```powershell
.\.venv\Scripts\python.exe -m experiments.run --preflight
.\.venv\Scripts\python.exe -m experiments.run --limit 1
```

预检成功时，其结果目录的 metrics.json 会显示 preflight_ok。第二条命令完成后，打开最新的 `results/<实验编号>/index.html`，可以并排看两张图，对照模型的英文回答和人工描述。若遇到错误，查看同目录的 run.log。只有 CPU 的电脑可在推理命令末尾加 `--device cpu --checkpoint-mmap`，单对图像耗时会更长。

### 4. 扩大实验

```powershell
.\.venv\Scripts\python.exe -m experiments.run --limit 10
.\.venv\Scripts\python.exe -m experiments.run --limit 100
.\.venv\Scripts\python.exe -m experiments.run --full
```

10 对用来检查能否连续运行，100 对用来做初步对照。两者都按测试文件名排序取前 N 对。全量使用测试集标注的 1,929 对。团队的两次 GPU 全量运行各耗时约 11 分钟，逐条生成的英文和 token（模型生成的文本单位）全部一致。

## 去哪里看结果

| 想知道什么 | 打开哪个文件 |
| --- | --- |
| 两次拍摄之间发生了什么，模型有没有描述对 | index.html |
| 某个样本的编号、图像路径、五条参考、模型输出、token 和耗时 | predictions.jsonl，每行一对图 |
| 分数、平均延迟、显存和执行成功率 | metrics.json 或 metrics.csv |
| 实验用了哪些设置、依赖，以及发生过什么错误 | config.json、environment.txt、run.log |
| 本次实验的简短说明 | summary.md |

两次全量实验的综合分均为 **77.84**，论文为 **78.13**。综合分将 BLEU-4、METEOR、ROUGE-L 和 CIDEr 按论文尺度取平均。逐项对比时，将 metrics.json 中的原始文本分数乘以 100。执行成功率 100% 表示每对图都生成了回答，描述是否符合图像还要结合参考和图像判断。[七项指标与论文对比](docs/VERIFICATION.md)

## 仓库里有什么，哪些文件需要自己准备

| 位置 | 内容和获取方式 |
| --- | --- |
| experiments/、src/、tests/ | 已提交。分别是运行入口、模型与评分模块、回归测试 |
| configs/、docs/ | 已提交。包含默认设置、资源清单、实验与架构说明 |
| .venv/ | 本地 Python 与依赖。按第 1 步创建 |
| third_party/ | 原作者代码。按第 2 步获取固定版本 |
| checkpoints/、datasets/ | 权重、分词器、评分资源及图像。按第 2 步下载 |
| results/ | 每次实验生成的本地记录和网页。运行第 3 或第 4 步生成自己的结果；历史汇总见 docs/ |

想跟代码时，从 experiments/run.py 开始，一对图依次经过 src/data、src/models 和 src/inference，生成的句子由 src/evaluation 评分。src/fault_injection 和 src/codecs 预留给后续故障注入与容错编码实验。[模型结构与核心函数](docs/ARCHITECTURE.md) · [扩展接口](docs/EXTENSIONS.md)
