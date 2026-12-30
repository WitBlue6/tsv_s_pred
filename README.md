# RDL 对准偏差的 S 参数预测

使用上下两层 RDL 的 X、Y 平移和旋转角，预测每组几何对应的 S21、S11 幅值曲线。输出以 dB 为单位，使用训练数据的频率网格。

## 网络结构

下图采用默认的 PCA 分量数。输入顺序为上层 X、Y、旋转角，再接下层 X、Y、旋转角。

```text
六个几何偏差 → 输入标准化 → 共享 MLP 6 → 64 → 64
                             ├─ S21 输出头 64 → 32 → 8  → PCA 解码 → S21 曲线
                             └─ S11 输出头 64 → 32 → 48 → PCA 解码 → S11 曲线
```

| 模块 | 计算 | 输出形状 |
| --- | --- | --- |
| 输入标准化 | 按列减去训练集均值，再除以对应标准差 | `[B, 6]` |
| 共享 MLP | `Linear(6, 64) → SiLU → Linear(64, 64) → SiLU` | `[B, 64]` |
| S21 输出头 | `Linear(64, 32) → SiLU → Linear(32, 8)` | `[B, 8]` |
| S11 输出头 | `Linear(64, 32) → SiLU → Linear(32, 48)` | `[B, 48]` |
| PCA 解码 | 两个输出头分别乘固定解码矩阵，再加回各自的平均曲线 | `[B, 2, F]` |

`B` 为一批几何的数量，`F` 为频点数。两个输出头预测标准化的 PCA 系数。S21 和 S11 的解码矩阵分别为 `[8, F]` 和 `[48, F]`，包含从训练集拟合的 PCA 基及系数尺度。模型按 S21、S11 的顺序返回两条 dB 曲线。标准化参数、解码矩阵和频率网格随权重文件一起保存。见 [model.py](model.py) 和 [data.py](data.py)。

## 1. 安装依赖

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.10 或以上版本。在仓库根目录安装依赖。

```bash
uv sync --locked
```

依赖版本由 `uv.lock` 锁定，环境位于 `.venv/`。Linux x86_64 使用 PyTorch 的 CUDA 12.8 构建，软件源配置见 [pyproject.toml](pyproject.toml)。

## 2. 准备数据

把自己的仿真数据放到 `datas/`，或在运行时用 `--data-dir` 指定目录。数据加载器会递归查找批次。每套输入和响应文件放在同一目录，文件名使用相同的数字后缀。

```text
datas/
└── batch_01/
    ├── Input_1.csv
    ├── S21_1.csv
    └── S11_1.csv
```

`Input_*.csv` 的表头如下，平移使用 µm，旋转角使用度。

```csv
ID,TopX_um,TopY_um,TopAngle_deg,BotX_um,BotY_um,BotAngle_deg
```

`S21_*.csv` 和 `S11_*.csv` 各保存一条响应的频率网格，下面是表头格式示例。

```csv
ID,0.1GHz_dB,0.2GHz_dB,0.3GHz_dB
```

每行代表一组几何。三个文件按批内 `ID` 对齐，所有响应文件使用相同且严格递增的频率列。同一几何的重复记录在曲线一致时合并，冲突的记录需先核对。`datas/` 和 `runs/` 已加入 Git 忽略规则。

## 3. 训练模型

```bash
uv run --locked python train.py --data-dir datas --device cpu --out-dir runs/baseline
```

使用 CUDA 时，将 `--device` 改为 `cuda`，并选择可用显卡。每次训练使用新的输出目录。

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python train.py \
  --data-dir datas --device cuda --out-dir runs/gpu
```

- **划分** 默认按批次比例抽取 50 组验证、50 组独立测试，其余用于训练。可用 `--val-size`、`--test-size` 和 `--seed` 调整划分。
- **PCA** 可用 `--s21-components` 和 `--s11-components` 调整。每个分量数上限取训练样本数减一与频点数中的较小值。
- **训练** 损失在解码后的 dB 曲线上计算，两条曲线的误差分别归一化，陷波频带的频点权重为普通频点的两倍。用验证集损失选择权重和早停，再报告独立测试误差。

S11 谷底局部损失默认权重为 `0.02`，可用 `--s11-local-weight` 调整。它在仿真谷底及其相邻两个频点计算误差，三个频点的权重比例为 1:2:1。对训练曲线在谷底两侧均单调的窗口，模型在训练和推理时都将输出约束为先下降后上升。该约束随 checkpoint 保存。`--s11-local-weight 0` 恢复原始全频损失和 PCA 输出。旧参数名 `--s11-depth-weight` 可作为局部损失权重的别名。

```bash
uv run --locked python train.py --data-dir datas --device cpu \
  --s11-local-weight 0.02 --out-dir runs/s11_local
```

| 产物 | 用途 |
| --- | --- |
| `best.pt` | 验证集损失最低的权重，包含输入标准化、PCA 解码矩阵和频率网格 |
| `split.csv` | 每组几何的批次、ID 和训练、验证或测试归属 |
| `history.csv` | 每轮训练损失、验证损失和学习率 |
| `metrics.json` | 验证集和测试集的 MAE、RMSE 及陷波误差 |
| `test_predictions.csv` | 测试集每组几何在每个频点的预测值和仿真值 |

### 训练 S11 谷底参数头

准备一个已有的 PCA 训练目录，再运行 `train_valleys.py`。它读取基线的 `best.pt` 和 `split.csv`，沿用原数据和划分并冻结基线权重。新增输出头学习谷底频率、深度和两侧形状。S21 和 S11 窗口外的曲线由基线提供。每个启用的 S11 窗口使用单调的两侧曲线与基线端点连接。

```bash
uv run --locked python train_valleys.py --base-run runs/s11_local \
  --data-dir datas --device cpu --out-dir runs/s11_landmarks
uv run --locked python evaluate.py --run-dir runs/s11_landmarks --index 12
```

新 checkpoint 可以直接用于下文的评估和预测命令。训练选用验证集频率误差、谷深误差和全频 MAE 的组合，重点评估训练集中位谷深达到 −20 dB 的窗口。

## 4. 用已有权重评估并绘图

将 `--run-dir` 指向含有 `best.pt` 和 `split.csv` 的训练目录，并用 `--data-dir` 指向原始数据。脚本沿用保存的测试划分，打印全测试集指标，并为所选工况绘制仿真值与预测值的对比。

```bash
# 查看测试集指标、每组输入和 S21、S11 的全频 MAE
uv run --locked python evaluate.py --run-dir runs/baseline --data-dir datas --list-cases

# 绘制列表中的第 1 组工况
uv run --locked python evaluate.py --run-dir runs/baseline --data-dir datas --index 1
```

`--list-cases` 用当前权重重算全测试集的 MAE、RMSE、分频带 MAE，以及各陷波的谷底频率和谷深误差（MAE 和 P95）。汇总还统计每个窗口中预测谷数超过仿真谷数的工况。清单含每组的 `S21_MAE_dB` 和 `S11_MAE_dB`。清单写到标准输出，汇总写到标准错误，便于用 `> cases.csv` 单独保存清单。

每组工况生成两张 PNG 图，默认保存为训练目录下的 `test_case_01_S21.png` 和 `test_case_01_S11.png`。每张图在同一个坐标轴上绘制全频曲线，蓝色实线为仿真值，橙色实线为模型预测值。用 `--output plots/comparison.png` 可保存为 `plots/comparison_S21.png` 和 `plots/comparison_S11.png`。如果列表中有 `batch_01` 下的 `R026`，也可以用 `--case batch_01 R026` 选择。先看全频 MAE 和 RMSE，再看各陷波窗口的谷底频率和谷深误差。频带定义见 [metrics.py](metrics.py)。

## 5. 预测新几何

准备一个使用相同输入列名的 CSV，`ID` 可省略。每组几何输出一条 S21 和一条 S11 曲线，结果长表包含频率、两条曲线的 dB 值和输入参数。

```bash
uv run --locked python predict.py --checkpoint runs/baseline/best.pt \
  --input new_geometries.csv --output runs/baseline/new_predictions.csv
```
