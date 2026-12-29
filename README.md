# RDL 对准偏差的 S 参数预测

输入上下 RDL 的六个几何偏差量，预测固定频率网格上的 S21 和 S11 幅值，单位为 dB。当前数据的网格为 0.1–60 GHz，步长 0.1 GHz。

```text
六个几何偏差 → 标准化 → 共享 MLP 6 → 64 → 64
                         ├─ S21 输出头 64 → 32 → 8  → PCA 解码 → S21 曲线
                         └─ S11 输出头 64 → 32 → 48 → PCA 解码 → S11 曲线
```

训练集拟合输入均值、标准差以及两组 PCA 基。模型权重文件包含这些参数和频率网格。训练损失在解码后的 dB 曲线上计算，每个通道分别归一化，陷波频带的频点权重是普通频点的两倍。验证集损失用于早停和选择 checkpoint。

## 数据和划分

数据目录可包含多级子目录。每批用同目录、同编号的 `Input_*.csv`、`S21_*.csv` 和 `S11_*.csv`，批内按 `ID` 对齐。两个响应文件必须使用相同的频率网格。输入按列名读取，顺序和单位如下。

```csv
ID,TopX_um,TopY_um,TopAngle_deg,BotX_um,BotY_um,BotAngle_deg
R001,0,0,0,0,0,0
```

当前 501 条记录中有一组重复零偏差工况，数据加载时会合并一致的重复项。剩余 **500 组几何**按批次比例抽取 **400 组训练、50 组验证、50 组独立测试**。默认随机种子为 42。独立测试集用于报告同批次采样范围内的新几何误差。若需评估对新批次或新工艺范围的泛化，另留整批数据验证。

## 安装与训练

需要 uv 和 Python 3.10 或更新版本。从仓库根目录运行 `uv sync --locked` 按 `uv.lock` 安装依赖，环境位于 `.venv/`。训练默认读取 `datas/`，可用 `--data-dir` 指定其他目录。

```bash
uv sync --locked
uv run --locked python train.py --device cpu --out-dir runs/local
```

通用依赖使用清华 PyPI 镜像。在 Linux x86_64 上，uv 从 PyTorch 官方源安装 CUDA 12.8 构建。在 `pku3090` 上可指定一张可用显卡，例如物理 GPU 0。

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked python train.py --device cuda --out-dir runs/gpu0
```

依赖通过 `uv add` 和 `uv remove` 管理，更新后一起提交 `pyproject.toml` 和 `uv.lock`。

每次训练使用一个新目录，避免覆盖已有结果。

| 文件 | 内容 |
| --- | --- |
| `best.pt` | 验证损失最低的模型，含预处理和频率网格 |
| `split.csv` | 每组几何的批次、ID 和划分归属 |
| `history.csv` | 每轮训练损失、验证损失和学习率 |
| `metrics.json` | 验证集、测试集的全频 MAE/RMSE、分频带 MAE、谷底频率和谷深误差 |
| `test_predictions.csv` | 独立测试集上逐几何、逐频点的预测值和真值 |

## 预测新几何

输入 CSV 使用上面六列几何参数，`ID` 可省略。每个输入对应 600 行输出，包含几何参数、`Freq_GHz`、`S21_dB` 和 `S11_dB`。

```bash
uv run --locked python predict.py --checkpoint runs/baseline/best.pt \
  --input new_geometries.csv --output runs/baseline/new_predictions.csv
```

## 用已有权重查看测试效果

将 `--run-dir` 指向已有的训练目录，例如 `runs/baseline` 或服务器上的 `runs/gpu0`。脚本从该目录读取 `best.pt` 和 `split.csv`，使用原来的 `datas/` 按批次和 ID 取回测试真值。它只做推理，输出全测试集的 MAE、RMSE 和谷值误差，并保存所选工况的 S21、S11 对比图。

```bash
# 列出测试集的编号、批次、ID 和六个输入值
uv run --locked python evaluate.py --run-dir runs/baseline --list-cases

# 对比第 2 组，默认保存为 runs/baseline/test_case_02.png
uv run --locked python evaluate.py --run-dir runs/baseline --index 2
```

也可以用 `--case 500groupTrainingSet_ZHR/100_2 R026` 代替 `--index 2`，或用 `--geometry` 按 CSV 列顺序传入原始的六个参数值。三种方式均从同一个测试集取真值。若训练时的数据路径有变化，可用 `--data-dir` 指定原始数据目录；用 `--output` 可另指定 PNG 路径。图中左侧是全频曲线，右侧是高频陷波的放大对比。
