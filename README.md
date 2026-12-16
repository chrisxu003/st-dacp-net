# ST-DACP-Net · Directional traffic forecasting

从道路传感器的历史观测预测未来多步车速或流量。模型分别聚合上游和下游信号，再按路段和时刻调节两路信号与本站观测的权重。

Forecast traffic with directional graph diffusion, adaptive gating and a temporal decoder.

[![CPU checks](https://github.com/chrisxu003/st-dacp-net/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/st-dacp-net/actions/workflows/test.yml)

## 快速运行

在仓库根目录使用 Python 3.11 虚拟环境。以下命令安装 CPU 版 PyTorch，运行示例并执行测试。无需下载研究数据或预训练权重。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m st_dacp_net --epochs 3
python -m pytest -q
```

## 模型与示例

[方向扩散与自适应门控](src/st_dacp_net/model.py) 使用接收节点作为邻接矩阵的行。道路 `u → v` 的权重写入 `A[v,u]`。模型从正向和反向图提取信号，融合后经因果时序卷积和 LSTM 解码，逐步输出未来观测。

[内置样例](src/st_dacp_net/cli.py) 模拟 3 个沿路排列的传感器与一次局部突变。每个窗口输入 8 步，预测 3 步。训练和测试的目标时段互不重叠。`mae` 是合成信号上的平均绝对误差，`horizon_mae` 按预测步长列出误差。

## 运行完整数据流程

数据需自行准备。将文件放在对应目录，PEMS04 的第一路观测为目标值。只使用来源可信的本地数据，含 Python pickle 的邻接文件会反序列化对象。

| 数据目录 | 所需文件 | 训练配置 |
| --- | --- | --- |
| `data/raw/PEMS04/` | `PEMS04.npz` 和含 `from,to,cost` 的 `PEMS04.csv`，若 NPZ 已包含邻接则 CSV 可省 | [pems04.json](configs/pems04.json) |
| `data/raw/METR-LA/` | `METR-LA.h5`、`adj_METR-LA.pkl` | [metr_la.json](configs/metr_la.json) |
| `data/raw/PEMS-BAY/` | `pems-bay.h5`、`adj_mx_bay.pkl` | [pems_bay.json](configs/pems_bay.json) |

在项目根目录运行以下命令。第一条命令构造过去 12 步到未来 12 步的预测窗口。

```bash
st-dacp-prepare --datasets PEMS04 --seq_len 12 --pred_len 12
st-dacp-train --config configs/pems04.json --device cpu
st-dacp-evaluate --dataset PEMS04 --checkpoint outputs/models/PEMS04/seed_42/best.ckpt
```

[预处理](src/st_dacp_net/data/data_loader.py) 按时间划分数据，只用训练区间计算归一化参数。[训练](src/st_dacp_net/train.py) 记录配置、环境和每轮指标，按验证集表现保存检查点。相同输出路径已存在检查点时默认停止，可以通过 `--out_root` 切换目录。[评估](src/st_dacp_net/evaluate.py) 会校验元数据和归一化参数一致性，并在原始单位下报告误差。

## 验证范围

[测试](tests) 覆盖方向图反转、缓存更新、时序因果性、门控正则梯度、数据切分、短训练和检查点重载。完整数据集与训练权重需另行准备。
