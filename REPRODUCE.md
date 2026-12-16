# 预测与解释的分离评估

[返回首页](README.md) · [基础操作](QUICKSTART.md) · [训练与评估源码](src/igat_lp/study.py)

另见[Cora 末层遮蔽、五种子独立训练和旧权重复验](PAPER_REPRODUCTION.md)。该实验使用独立的输入配置、检查点与数值基准。

## 1. 准备数据

默认使用 NetworkX 自带的空手道俱乐部网络。`--format csv` 读取 `source,target`，`--format cora` 读取空白分隔的两列引用记录。`--format planetoid` 只读可信本地 `ind.cora.graph` 的整数邻接表，忽略文本属性与类别。切勿加载来源不明的二进制文件。

采用 Planetoid 版 Cora 的 2,708 个节点和 5,278 条无向边。每个种子的测试集含 528 条正边和 528 条负边。

## 2. 在仓库根目录运行

按首页安装依赖。`--out` 必须指向新目录。若只需要验证安装与训练链路，直接运行首页的内置算例即可。

```bash
python -m igat_lp.research --format planetoid --input data/ind.cora.graph --epochs 12 --seeds 7 19 42 --out outputs/case
python -m igat_lp.research --out outputs/case --input data/ind.cora.graph --verify
```

训练时传入的数据文件必须在复验时原样提供。若文件与本仓库中记录的输入逐字节相同，可在第二条命令末尾加 `--reference benchmarks/case.json`。压缩头或 Excel 元数据改变也会影响输入指纹。自备等价数据可以使用自己的报告和检查点复验。

## 3. 训练与评估协议

1. 去掉重复方向后，约 60% 的无向边用于消息传播，20% 用作训练标签，10% 验证，10% 测试。三组标签各自配等量负例，所有负例均从已知边的补集无放回抽取。任何监督边及其反向都不能进入传播图。
2. 用度中心性与 HITS 生成特征，每次前向传播重新筛选关键邻居。联合优化 Focal Loss、逐步调整的余弦间隔及 L2 惩罚。按验证集 ROC-AUC 选择权重，平分时选择验证 BCE 更低者。
3. 在同一份测试集上比较 IGAT、共同邻居、Adamic–Adar 和度乘积。每个启发式算法只访问传播图。
4. 取测试端点关联的传播边，按最后一层注意力排序。同一无向边取两端最大权重。删除预算默认占候选边的 20%，受有效注意力边数限制。固定模型参数，同时移除两个方向并重新编码。对照组从同一候选池随机抽取等量边，独立重复 5 次。

## 4. 读取结果

| 文件 | 内容 |
| --- | --- |
| `outputs/case/report.json` | 配置、版本、输入指纹、训练历史、逐种子指标、汇总统计与权重校验值 |
| `outputs/case/seed-7.pt` 等 | 用于恢复评估状态的检查点，未包含优化器续训进度 |
| [benchmarks/case.json](benchmarks/case.json) | 本次实际数据的配置与逐种子指标 |
| [benchmarks/reference.json](benchmarks/reference.json) | 无外部输入文件的四轮数值基准 |

`--verify` 从本地报告读取配置，不重新训练。在 CPU 上以单线程和固定种子重建数据，校验权重文件的 SHA-256，然后逐字段比较重新计算出的评估结果。只加载本机生成或已确认可信的检查点。

`--reference` 还会检查每个种子的指标和汇总值。浮点数使用相对容差 `1e-5` 和绝对容差 `1e-6`。不同硬件、数学库或排序并列处理可能导致偏差。单次权重复验通过只证明本地评估可重放。独立重训后再通过数值基准，才能确认当前环境复现了对应结果。

## 5. 检查代码

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

[持续集成](.github/workflows/test.yml) 在 Linux CPU 上执行上述检查、单模型示例和两种子短训练，并在独立进程中验证权重。持续集成不需要访问实际研究数据。
