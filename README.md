# IGAT-LP · 一条链路预测可以解释到哪一步？

*Interpretable link prediction from graph structure alone*

[![CPU checks](https://github.com/chrisxu003/igat-lp/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/igat-lp/actions/workflows/test.yml)　[单条边示例](QUICKSTART.md) · [编码器](src/igat_lp/model.py) · [全测试集实验](src/igat_lp/study.py)

当节点属性缺失、只能看到部分连接时，模型为什么给两个节点打出高分？IGAT-LP 保留了每个端点选中的邻居和对应的注意力权重。通过重新编码删边后的图，还可以直接测量这个判断有多依赖某一条连接。

**从注意力到可检验的解释**　[Cora 最后一层遮蔽实验](PAPER_REPRODUCTION.md)固定图结构和第一层表示，只改变末层收到的消息。旧权重复验中，遮蔽最高权重邻居造成的 AUC 降幅更大。五次独立训练观察到更大的平均分数变化，未重现相同的 AUC 优势。下文的整图删边实验回答另一个问题，删边会同时改变结构特征和可选邻居。

## 从一次预测开始

用[随仓库提供的边表](examples/edges.csv)运行单条边解释。在仓库根目录使用 Python 3.11 虚拟环境。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m igat_lp --input examples/edges.csv --epochs 10 --ablate
```

本次 CPU 运行返回的留出边是 **1–2**，两个端点的余弦分数为 **0.9535**。节点 0 在两端都拿到了最高注意力权重。

| 从哪一端看 | 最后一层选中的邻居及权重 | 单独移除与 0 的连接 | 原分数减去新分数 |
| --- | --- | --- | ---: |
| 节点 1 | 0 为 0.5051，14 为 0.4949 | 移除 1–0 | −0.0011 |
| 节点 2 | 0 为 0.5143，4 为 0.4857 | 移除 2–0 | +0.3020 |

两个权重相近，删边后得到的结论却相差很大。移除 1–0 后，分数略有上升。移除 2–0 后，分数明显下降。注意力权重在各自的邻域内归一化，无法直接当作对整条候选边的贡献率。

## 从结构到分数

1. **构造输入。** 只在允许传播消息的图上计算度特征与 HITS 枢纽分数。前者描述局部连接，后者通过邻接矩阵与转置矩阵交替传播获得。两路特征各自归一化、投影，再拼接融合。节点文本和类别不参与预测。
2. **筛选邻居。** 每层先将当前节点表示投影到新空间，按余弦相似度排列一跳邻居，用累计相似度规则决定保留数量。默认目标比例为 0.85，邻居足够时至少保留两个。模型缓存邻接关系，每次前向传播仍会重算相似度。
3. **聚合与解码。** 两层图注意力分别对入选邻居加权，将邻域信息与节点自身表示融合，并保留残差连接。解码器直接计算端点表示的余弦相似度。0.9535 是排序分数，不能解读为 95.35% 的连边概率。
4. **训练与选择。** 下文的 `igat_lp.research` 入口将 Focal Loss、随轮次变化的正负样本余弦间隔和 L2 惩罚联合优化。按验证集 ROC-AUC 选权重，分数相同时比较验证集二元交叉熵。

[结构特征与关键邻居选择](src/igat_lp/model.py) · [边划分](src/igat_lp/experiment.py) · [损失与模型选择](src/igat_lp/study.py)

## 一条边的观察能否推广到整张图？

单条边示例逐一移除端点关联边。下面的 Cora 实验改用固定的全部测试节点对，同时比较预测能力与删边敏感性。

**先隔离测试信息。** Planetoid Cora 包含 2,708 个节点和 5,278 条无向边。其中 3,168 条构成传播图，1,055 条作为训练正例，527 条用于验证，528 条用于测试。每组标签配等量互斥负例。所有监督边及反向边都不会进入传播图。[划分与空操作测试](tests/test_holdout.py)还检查了不删边时邻接顺序是否保持不变。

**再比较预测能力。** 训练 12 轮，种子为 7、19、42。IGAT 的平均 ROC-AUC 为 **0.5023**，低于共同邻居的 0.6305、Adamic–Adar 的 0.6307 和度乘积的 0.6169。三个种子的验证集都选中了最后一轮。当前区分能力接近随机水平，是否已充分收敛仍需更长的验证曲线判断。

**最后固定权重做干预。** 在与测试端点相连的传播边中，同一条无向边取两端可用注意力的最大值。按 20% 的候选边预算删除高权重边，再从相同候选池等量随机删除，重复五次。每次同时移除两个方向，重新计算结构特征和节点表示。

| 对同一批 1,056 个测试节点对的影响 | 按注意力移除 | 等量随机移除 |
| --- | ---: | ---: |
| 余弦分数变化绝对值的均值 | 0.3646 | 0.1089 |
| 删边前 AUC 减去删边后 AUC | −0.0207 | −0.0077 |

高权重删边引起了更大的分数变化，但负的 AUC 降幅表示删边后排序反而改善。这支持模型对这些边更敏感，尚不足以说明它们提高了预测质量。删边同时改变结构输入、邻居集合和注意力分配，也无法单独识别某个权重的因果作用。

## 复查实验

内置空手道俱乐部网络可以直接运行。使用尚不存在的输出目录，训练后在新进程中加载检查点。

```bash
python -m pytest -q
python -m igat_lp.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m igat_lp.research --out outputs/reference --verify
```

在最后一条命令后追加 `--reference benchmarks/reference.json` 可与[内置数值记录](benchmarks/reference.json)比较。Cora 的输入要求、训练命令和[逐种子结果](benchmarks/case.json)见[复验指南](REPRODUCE.md)。本页展示公开实现下的独立评估，原论文的完整数据集和基线组合未在此重跑。

**相关论文**

Xu, Z., Li, J., Moulitsas, I. *An interpretable link prediction model based on Graph Attention Networks*. Physica A: Statistical Mechanics and its Applications, 2026, 700, 131927.
