# 在 Cora 上分开检验预测准确性与解释

[首页](README.md) · [独立训练](src/igat_lp/paper.py) · [旧权重回放](src/igat_lp/revision.py) · [数值记录](benchmarks/paper.json)

高注意力邻居被遮蔽后，预测分数是否改变？改变后，模型能否继续把真实边排在负例前面？第一问衡量模型对消息的敏感性，第二问才涉及这些消息对排序的帮助。两个量在这组实验里给出了不同的答案。

## 先固定干预对象

[模型](src/igat_lp/model.py)只用训练图的度和 HITS 特征。末层输入是前一层的节点表示。对每个测试端点，先按表示相似度选择邻居，再计算归一化注意力。只对入选邻居至少有两个的端点进行下列配对操作。

1. 冻结传播图、结构特征、第一层输出和入选集合。
2. 对所有符合条件的端点同时屏蔽一条消息。实验组屏蔽注意力最高者，对照组从其余入选邻居中均匀抽取一个。每个端点在一次试验中只处理一次。
3. 对剩余消息重新归一化，重算端点表示。使用同一批正负节点对计算余弦分数和 AUC。随机组重复五次。
4. 分数变化取每对节点干预前后分数之差的绝对值再平均。AUC 降幅保留符号，负值代表干预后排序改善。

[批量计算测试](tests/test_paper.py)核对了向量化聚合与逐节点实现、被屏蔽消息的权重及剩余权重和。[整图删边实验](REPRODUCE.md)还会改变结构特征与邻居选择，两种干预的降幅需要分别解释。

## 从头训练的五次留出评估

每次随机打乱 Cora 的 5,278 条无向边。4,224 条训练边参与编码和训练，另有 527 条验证边和 527 条测试边。反向边随原边归组。验证和测试分别配等量不重复的非边，训练负例排除所有已知正边及已留用的负例。这个实验衡量未见边预测。用编码器已见边作正例得到的是图重构结果。

`prepare` 负责划分，`attend` 按当前特征重新计算邻居选择，`train` 在相同数据上训练 IGAT 和两层 GCN。两个模型都使用 32 维隐藏层、余弦解码、每条正例两个负例、焦点损失和余弦间隔约束。第 12 轮起优先采样绝对分数小于 0.5 的负例。最多 200 轮，按验证集最佳 F1 选权重，连续十次检查未改善时停止。评估温度为 0.3。

| 独立训练 | IGAT | GCN | 共同邻居 | Adamic–Adar | 度乘积 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 测试 ROC-AUC 均值 | 0.49623 | 0.64234 | 0.70302 | 0.70375 | 0.62800 |

| 末层干预 | 最高注意力 | 随机非最高 |
| --- | ---: | ---: |
| 平均绝对分数变化 | 0.022301 | 0.007612 |
| 平均 AUC 降幅 | 0.000638 | 0.002647 |

五次训练的 IGAT AUC 在 0.4462 至 0.6157 之间。最高权重消息引发的平均分数变化更大。只有两次划分中，它的 AUC 降幅大于随机对照。这组结果未显示稳定的预测优势或稳定的排序贡献。

## 同一份历史权重能否复核原有遮蔽实验？

可以在 Cora 上近似对齐原记录。历史运行与上表有三项差异，分别是权重、划分方式和评估温度。`revision.py` 按 Planetoid 的目标节点优先顺序建边，固定种子 46，使用 PyG 的 RandomLinkSplit。测试时用训练和验证共 4,751 条边作传播图。527 条测试正边和 527 条负边涉及 1,431 个端点，1,101 个端点具备有效对照。温度为 0.5。

| 单一检查点 | 原实验汇总 | CPU 独立回放 |
| --- | ---: | ---: |
| 原始 AUC | 0.689150 | 0.689132 |
| 最高注意力遮蔽后的 AUC 降幅 | 0.015639 | 0.015636 |
| 随机非最高遮蔽后的 AUC 降幅 | 0.010439 | 0.010426 |

三项绝对差均小于 0.00002。这个检查点支持更大的最高注意力遮蔽降幅。它无法替代五次独立训练的结论。仓库只提供[回放摘要与指纹](benchmarks/revision.json)，未分发历史权重。

## 复算

在仓库根目录使用 Python 3.11。将可信来源的 [Planetoid Cora 邻接表](https://github.com/kimiyoung/planetoid/blob/master/data/ind.cora.graph)保存为 `data/ind.cora.graph`。使用新输出目录。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m igat_lp.paper --input data/ind.cora.graph --seeds 42 43 44 45 46 --epochs 200 --out outputs/cora
python -m igat_lp.paper --input data/ind.cora.graph --out outputs/cora --verify --reference benchmarks/paper.json
```

`--verify` 读取本次训练的检查点，重算完整干预结果。`--reference` 还会核对输入指纹、每次划分、最佳轮次和五组随机对照。跨平台数值差异可先通过去掉 `--reference` 单独核对本机的 `report.json`。

只有持有相同可信历史权重时才运行以下命令。它严格加载全部参数，并核对文件指纹和回放结果。

```bash
python -m pip install -c constraints-cpu.txt -e ".[revision]"
python -m igat_lp.revision --input data/ind.cora.graph --checkpoint weights/best_model.pth --reference benchmarks/revision.json
```

没有数据时，`python -m pytest -q` 可检查划分、遮蔽和[公开统计值](tests/test_published_results.py)。本页覆盖单一数据集，不推断其他数据集的结论。
