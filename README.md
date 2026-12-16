# IGAT-LP · Interpretable link prediction

[![CPU checks](https://github.com/chrisxu003/igat-lp/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/igat-lp/actions/workflows/test.yml)

在不含测试边的传播图上学习表示，对同一组预测逐次删除高注意力边与等量随机边，检验预测对邻居的敏感程度。

Structure-only link prediction with adaptive neighbor selection and graph attention.

[核心模型](src/igat_lp/model.py) · [实验实现](src/igat_lp/study.py) · [复验指南](REPRODUCE.md) · [基础示例](QUICKSTART.md) · [关键测试](tests/test_holdout.py)

## 结构链路预测与全测试集删边验证

**Cora**

采用 Planetoid 版 Cora 的 2,708 个节点和 5,278 条无向边。每个种子的测试集含 528 条正边和 528 条负边。下表是当前实现的独立实验结果，训练 12 轮，使用 7、19、42 三个种子。数值为跨种子均值和总体标准差。

| 指标 | 均值 | 标准差 |
| --- | ---: | ---: |
| IGAT ROC-AUC | 0.5023 | 0.0098 |
| 共同邻居 ROC-AUC | 0.6305 | 0.0112 |
| Adamic–Adar ROC-AUC | 0.6307 | 0.0110 |
| 度乘积 ROC-AUC | 0.6169 | 0.0171 |
| 高注意力删边 AUC 降幅 | -0.0207 | 0.0092 |
| 随机删边 AUC 降幅 | -0.0077 | 0.0057 |
| 高注意力删边平均绝对分数变化 | 0.3646 | 0.0179 |
| 随机删边平均绝对分数变化 | 0.1089 | 0.0032 |

当前分割和训练轮次下，IGAT 在 Cora 上的 AUC 低于三组启发式基线。高注意力边对应更大的分数变化，但 AUC 降幅为负代表删除后排序反而改善。分数敏感性和有益贡献是两个问题。此协议变动会同时改变结构特征和聚合邻域，不能从中推断因果贡献。

[查看逐种子记录](benchmarks/case.json) · [数据要求与评估口径](REPRODUCE.md)

## 从安装到复验

在仓库根目录使用干净的 Python 3.11 虚拟环境。以下命令使用空手道俱乐部网络，无需下载研究数据。四轮短训练用于检查数值可复现性。上表的实际数据实验另见[完整命令](REPRODUCE.md)。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m pytest -q
python -m igat_lp.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m igat_lp.research --out outputs/reference --verify
```

训练保存每个种子的模型与 `report.json`。最后一条命令在新进程中加载检查点，重新计算评估结果，发生偏差时以非零状态退出。要与已提交的[数值基准](benchmarks/reference.json)核对，可在最后一条命令末尾加 `--reference benchmarks/reference.json`。

## 研究范围

此处记录本仓库的评估协议和本次 CPU 实验。原始研究数据、历史权重与整套论文对照实验未随仓库分发。

## 相关研究

Xu, Z., Li, J., Moulitsas, I. *An interpretable link prediction model based on Graph Attention Networks*. Physica A: Statistical Mechanics and its Applications, 2026, 700, 131927.
