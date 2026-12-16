# IGAT-LP · Interpretable link prediction

仅用网络结构预测潜在连接，展示模型在两个端点上选择了哪些邻居，并用删边实验检查这些邻居对预测分数的影响。

Structure-only link prediction with adaptive neighbor selection and graph attention.

[![CPU checks](https://github.com/chrisxu003/igat-lp/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/igat-lp/actions/workflows/test.yml)

## 快速运行

在仓库根目录使用 Python 3.11 虚拟环境。以下命令安装 CPU 版 PyTorch，运行示例并执行测试。无需下载研究数据或预训练权重。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m igat_lp --input examples/edges.csv --epochs 10 --ablate
python -m pytest -q
```

## 输入与评估

[边表](examples/edges.csv) 使用 `source,target` 两列。节点标识可以是字符串，输入至少需要 5 条不同的无向边和足够的未连接节点对。反向重复边自动合并，自环会被拒绝。

[评估代码](src/igat_lp/experiment.py) 固定随机种子后划分三组互斥的边。约 60% 用于消息传播，约 20% 用于训练解码目标，其余用于测试。负例从已知边的补集中采样，训练和测试各自保持正负样本数相同。测试边的两个方向均不进入传播图。

[编码器](src/igat_lp/model.py) 从度中心性和 HITS 分数构建节点特征。两层注意力按当前表示重算相似性和邻居选择。解码器输出两端表示的余弦相似度。

## 怎样读输出

| 字段 | 含义 |
| --- | --- |
| `test_roc_auc` | 测试集中正例分数高于负例的排序能力 |
| `example_edge`、`cosine_score` | 一条留出正边及其余弦分数 |
| `last_layer_attention` | 这条边两个端点在最后一层选中的邻居与归一化权重 |
| `edge_sensitivity` | 加入 `--ablate` 时，逐条移除端点关联的传播边，再计算同一对节点的分数 |

删边时固定模型参数，两个方向同时移除。`top_score_drop` 是移除最高注意力邻居对应边后的分数降幅。`uniform_mean_drop` 是枚举该端点所有关联边所得的平均降幅，包含最高权重边。负数表示删边后分数上升。该对照只解释一个样本，注意力大小本身无法证明因果关系。大图可省略 `--ablate` 以减少重复编码。

## 相关论文

Xu, Z., Li, J., Moulitsas, I. *An interpretable link prediction model based on Graph Attention Networks*. Physica A: Statistical Mechanics and its Applications, 2026, 700, 131927.

这里提供模型与单图评估入口。示例图用于检验流程，论文中的多数据集基准和完整消融实验不在此示例范围内。
