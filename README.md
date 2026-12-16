# ST-DACP-Net · Directional traffic forecasting

[![CPU checks](https://github.com/chrisxu003/st-dacp-net/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/st-dacp-net/actions/workflows/test.yml)

每个随机种子从相同初始化训练两次，检验引入上下游信息后，逐步预测误差和峰值时间偏差是否改善。

Forecast traffic with directional graph diffusion, adaptive gating and a temporal decoder.

[核心模型](src/st_dacp_net/model.py) · [实验实现](src/st_dacp_net/study.py) · [复验指南](REPRODUCE.md) · [基础示例](QUICKSTART.md) · [关键测试](tests/test_comparison.py)

## 路网方向扩散的配对消融

**PEMS04**

PEMS04 前 864 个五分钟观测时刻。在最大弱连通分量按节点编号固定起点，广度优先取 24 个传感器，保留 27 条道路边。下表是当前实现的独立实验结果，训练 12 轮，使用 7、19、42 三个种子。数值为跨种子均值和总体标准差。

| 指标 | 均值 | 标准差 |
| --- | ---: | ---: |
| 方向扩散 MAE | 39.5769 | 1.5442 |
| 自环对照 MAE | 39.4524 | 1.6014 |
| 最近观测 MAE | 46.5930 | 0.0000 |
| 方向扩散 RMSE | 56.7190 | 1.0228 |
| 方向扩散峰值偏差，步 | 3.6723 | 0.1216 |
| 自环对照峰值偏差，步 | 3.6517 | 0.0809 |
| 最近观测峰值偏差，步 | 3.0434 | 0.0000 |

在此短序列上，两个学习模型的 MAE 均低于最近观测基线。方向图与自环对照结果接近，方向图的 MAE 略高。最近观测会给出常量序列，按约定预测峰值在首步。窗口峰值指标有别于按自然日统计的峰值时间差。

[查看逐种子记录](benchmarks/case.json) · [数据要求与评估口径](REPRODUCE.md)

## 从安装到复验

在仓库根目录使用干净的 Python 3.11 虚拟环境。以下命令使用六个传感器的合成流量，无需下载研究数据。四轮短训练用于检查数值可复现性。上表的实际数据实验另见[完整命令](REPRODUCE.md)。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m pytest -q
python -m st_dacp_net.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m st_dacp_net.research --out outputs/reference --verify
```

训练保存每个种子的模型与 `report.json`。最后一条命令在新进程中加载检查点，重新计算评估结果，发生偏差时以非零状态退出。要与已提交的[数值基准](benchmarks/reference.json)核对，可在最后一条命令末尾加 `--reference benchmarks/reference.json`。

## 研究范围

此处记录本仓库的评估协议和本次 CPU 实验。原始研究数据、历史权重与整套论文对照实验未随仓库分发。
