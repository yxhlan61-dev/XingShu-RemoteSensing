# WikiText 数据集说明

本项目使用 Salesforce 发布的 **WikiText-2-Raw**（`wikitext-2-raw-v1`），供 Pythia-14M 和 DistilGPT2 运行英文下一 token 预测。固定修订版为 `b08601e04326c79dfdd32d625aee71d232d685c3`。本页为本地中文说明，英文数据卡和机器可读元数据保存在 [README.upstream.md](README.upstream.md)。

## 数据来源与版本

WikiText 由维基百科的优良条目和特色条目提取而来，整套语料超过 1 亿个 token。数据集保留文章结构、大小写、标点和数字，适合语言建模和长距离依赖研究。与预处理过的 Penn Treebank（PTB）相比，WikiText-2 的规模超过其 2 倍，WikiText-103 超过其 110 倍，词表也更大。

WikiText-2 和 WikiText-103 各提供两种版本。Raw 版保留词表外文本，供模型使用自己的分词器。普通版按预设词表将词表外词项替换为 `<unk>`。上游四个配置的划分如下。

| 配置 | 训练集 | 验证集 | 测试集 |
| --- | ---: | ---: | ---: |
| `wikitext-103-raw-v1` | 1,801,350 | 3,760 | 4,358 |
| `wikitext-103-v1` | 1,801,350 | 3,760 | 4,358 |
| **`wikitext-2-raw-v1`（本项目）** | **36,718** | **3,760** | **4,358** |
| `wikitext-2-v1` | 36,718 | 3,760 | 4,358 |

## 本地数据文件

三个 Parquet 文件都位于 `wikitext-2-raw-v1/`，合计约 7.75 MB。各划分均含一个字符串字段 `text`。行数包括空文本行，token 数取决于具体分词器。

| 划分 | 本地文件 | 行数 |
| --- | --- | ---: |
| 训练集（train） | [train-00000-of-00001.parquet](wikitext-2-raw-v1/train-00000-of-00001.parquet) | 36,718 |
| 验证集（validation） | [validation-00000-of-00001.parquet](wikitext-2-raw-v1/validation-00000-of-00001.parquet) | 3,760 |
| 测试集（test） | [test-00000-of-00001.parquet](wikitext-2-raw-v1/test-00000-of-00001.parquet) | 4,358 |

项目按原顺序读取 `text`，用双换行拼接，再用各模型自带的分词器编码。正式 Golden Run 使用 test 划分。验证集用于数值一致性校准。上游原始文件的修订版和校验值见 [manifest.json](manifest.json)，实验细节见 [数据集与评价机制](../../docs/WIKITEXT_EVALUATION.md)。

## 使用与引用

上游数据卡的元数据列出 `CC BY-SA 3.0` 和 `GFDL`，正文的许可证段落链接到 `CC BY-SA 4.0`。上游对采集与标准化细节、个人与敏感信息、偏差和其他局限仍标记为待补充。可在原始数据卡中核对这些字段。[上游原始数据卡](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)

引用语料时可使用 Stephen Merity、Caiming Xiong、James Bradbury 和 Richard Socher 在 2016 年发表的论文。[Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843)
