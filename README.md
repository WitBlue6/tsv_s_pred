# RDL 对准偏差的 S 参数预测

使用上下两层 RDL 的 X、Y 平移和旋转角，预测每组几何对应的 S21、S11 幅值曲线。输出以 dB 为单位，使用训练数据的频率网格。第一阶段训练全频 PCA 基线，第二阶段在基线上训练 S11 谷底参数头。

## 网络结构

输入顺序为上层 X、Y、旋转角，再接下层 X、Y、旋转角。下图采用默认 PCA 分量数。`B` 为批大小，`F` 为频点数，`K` 为启用谷底参数头的 S11 窗口数。

```text
六个几何偏差 → 输入标准化 → 共享 MLP 6 → 64 → 64
                             ├─ S21 PCA 头 64 → 32 → 8  → S21 全频曲线
                             ├─ S11 PCA 头 64 → 32 → 48 → S11 全频基线
                             └─ S11 谷底头 64 → 64 → 14 × K
                                  → 重建 S11 窗口内曲线，拼接窗口外基线
```

| 模块 | 计算 | 输出形状 |
| --- | --- | --- |
| 输入标准化 | 按列减去训练集均值，再除以对应标准差 | `[B, 6]` |
| 共享 MLP | `Linear(6, 64) → SiLU → Linear(64, 64) → SiLU` | `[B, 64]` |
| S21 PCA 头 | `Linear(64, 32) → SiLU → Linear(32, 8)` | `[B, 8]` |
| S11 PCA 头 | `Linear(64, 32) → SiLU → Linear(32, 48)` | `[B, 48]` |
| S11 谷底头 | `Linear(64, 64) → SiLU → Linear(64, 14 × K)` | `[B, K, 14]` |
| 曲线输出 | 按 S21、S11 的顺序返回各频点的 dB 值 | `[B, 2, F]` |

**第一阶段**由两个 PCA 头预测标准化系数。系数分别乘上 `[8, F]` 和 `[48, F]` 的解码矩阵，再加回各自的平均曲线。两套 PCA 基和输入标准化参数都由训练集拟合。

**第二阶段**冻结共享 MLP 和两个 PCA 头，为每个启用的 S11 窗口预测 14 个参数，包括谷底频率、谷深、左侧 6 个形状权重和右侧 6 个形状权重。S21 全频、S11 窗口外的曲线以及窗口的两个端点都来自基线。窗口内先把谷底和端点转换为线性功率，再通过非负权重组合单调基函数，从谷底向两侧端点递增。转换回 dB 并拼接后，每个启用窗口最多只有一个谷。见 [model.py](model.py) 和 [data.py](data.py)。

## 1. 安装依赖

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.10 或以上版本。在仓库根目录安装依赖。

```bash
uv sync --locked
```

依赖版本由 `uv.lock` 锁定，环境位于 `.venv/`。Linux x86_64 使用 PyTorch 的 CUDA 12.8 构建，软件源配置见 [pyproject.toml](pyproject.toml)。

## 2. 准备数据

把仿真数据放到 `datas/`，或在运行时用 `--data-dir` 指定目录。数据加载器递归查找批次。每批的输入和响应文件放在同一目录，文件名使用相同的后缀。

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

`S21_*.csv` 和 `S11_*.csv` 的频率列以 GHz 标记，列值为 dB。表头格式示例如下。

```csv
ID,0.1GHz_dB,0.2GHz_dB,0.3GHz_dB
```

每行代表一组几何。三个文件按批内 `ID` 对齐，所有响应文件使用相同且严格递增的频率列。同一几何的重复记录在曲线一致时合并，冲突的记录需先核对。`datas/` 和 `runs/` 已加入 Git 忽略规则。

## 3. 训练模型

### 第一阶段训练 PCA 基线

```bash
uv run --locked python train.py --data-dir datas --device cpu --out-dir runs/baseline
```

使用可用的 CUDA 显卡时，将 `--device` 改为 `cuda`。每次训练使用新的输出目录。

- **划分** 默认按批次比例抽取 50 组验证、50 组独立测试，其余用于训练。用 `--val-size`、`--test-size` 和 `--seed` 调整划分。
- **PCA** 用 `--s21-components` 和 `--s11-components` 调整分量数。上限取训练样本数减一和频点数中的较小值。
- **训练损失** 对解码后的 dB 误差按通道归一化，再计算 Smooth L1。陷波频带的频点权重为普通频点的两倍。S11 另有谷底局部损失，对仿真谷底及左右相邻点按 1:2:1 加权。
- **单谷约束** 对训练曲线在谷底两侧均单调的窗口，模型输出约束为先下降后上升。参数 `--s11-local-weight` 默认为 `0.02`，设为 `0` 使用原始全频损失和 PCA 输出。

### 第二阶段训练 S11 谷底参数头

```bash
uv run --locked python train_valleys.py --base-run runs/baseline \
  --data-dir datas --device cpu --landmark-head depth-attention --valley-loss base \
  --out-dir runs/s11_landmarks
```

`--base-run` 指向第一阶段的训练目录。第二阶段读取其中的 `best.pt` 和 `split.csv`，冻结基线权重并复用同一份数据和划分。它只在训练曲线符合单谷条件的 S11 窗口学习新参数。新版 `best.pt` 包含两阶段的完整权重，可直接用于评估和预测。

第二阶段的损失为全频损失加上三项辅助损失。S11 谷底局部项的权重为 0.02，谷底频率项为 0.025，谷深项为 0.02。后两项分别用 0.1 GHz 和 3 dB 归一化误差，再计算 Smooth L1。频率标签由仿真谷底附近三个采样点在功率域做二次插值得到。谷深监督比较预测和仿真在原频率网格上各自的最小 dB 值。

### 谷底网络与损失实验

第二阶段支持切换谷底网络和损失。所有实验使用第一阶段的同一份数据划分和基线权重，沿用上述单谷重建。

| `--landmark-head` | 结构 |
| --- | --- |
| `mlp` | 默认的共享 MLP，从 64 维基线特征输出全部窗口参数 |
| `window-mlp` | 将 6 个标准化几何量与 64 维基线特征拼接，每个窗口用独立的 `70 → 32 → 14` MLP |
| `attention` | 将 6 个几何量、1 个基线特征和每个窗口的查询向量映射为 32 维 token，经一层 4 头 Transformer 输出窗口参数 |
| `depth-attention` | 用分窗口 MLP 预测全部参数，再用小 Transformer 为每个窗口的谷深参数提供一个修正量 |
| `depth-mlp` | 用参数量接近的 `70 → 150 → K` MLP 提供同样的谷深修正，用于与注意力对照 |

`--valley-loss base` 使用上述第二阶段损失。`tail` 在此基础上，对每个窗口中当前批次谷深误差最大的四分之一工况加权。`joint` 增加一个可微损失，同时提高真实谷底 ±0.1 GHz 内的频率得分和 2 dB 谷深容差内的得分。频率得分由预测窗口的 dB 值经 softmax 得到，谷深得分由误差经 sigmoid 得到。各组仍以相同的验证目标保存最佳权重。

```bash
uv run --locked python train_valleys.py --base-run runs/baseline \
  --data-dir datas --device cpu --landmark-head window-mlp --valley-loss base \
  --epochs 240 --seed 42 --out-dir runs/window_mlp
```

### 一阶段联合训练

`test` 分支上的 `--from-scratch` 从随机初始化开始，在一次训练中同时更新共享 MLP、PCA 系数头和 S11 谷底参数头。PCA 基、频率网格和标准化参数由训练数据计算。单谷解码器保留在前向传播中，反向传播会更新共享特征以及参与窗口端点预测的 PCA 头。

```bash
uv run --locked python train_valleys.py --from-scratch --data-dir datas \
  --landmark-head depth-attention --epochs 400 --seed 42 --out-dir runs/joint_attention
```

用 `--split-file runs/baseline/split.csv` 复用已有划分并控制对照条件。一阶段模式只读取该 CSV，使用新初始化的网络权重。用 `--landmark-head shared-linear` 让同一个 64 维骨干特征直接通过线性层输出所有谷底参数。用 `--pca-anchor-weight 0.1` 可额外监督 S11 的 PCA 基线曲线。 用 `--s21-loss-weight` 调整 S21 全频损失权重，默认为 1。训练产物仍可用 `evaluate.py` 和 `predict.py` 读取。

### 训练产物

| 产物 | 用途 |
| --- | --- |
| `best.pt` | 按本阶段的验证目标选出的权重，包含预处理和频率网格 |
| `split.csv` | 每组几何的批次、ID 和训练、验证或测试归属 |
| `history.csv` | 每轮训练损失、验证指标及学习率 |
| `metrics.json` | 验证集和测试集的全频、局部及陷波误差 |
| `test_predictions.csv` | 测试集每组几何在每个频点的预测值和仿真值 |

## 4. 比较两阶段的效果

用各运行目录的 `best.pt` 和 `split.csv` 复算同一批测试工况的指标。运行时使用与训练时相同层级的数据目录。

```bash
uv run --locked python evaluate.py --run-dir runs/baseline --data-dir datas --list-cases
uv run --locked python evaluate.py --run-dir runs/s11_landmarks --data-dir datas --list-cases
```

汇总包含全频 MAE、RMSE、各陷波频带的 MAE、谷底频率和谷深误差的 MAE 与 P95，以及预测谷数超过仿真谷数的工况数。样本清单包含每组的两条曲线 MAE。用 `> cases.csv` 可单独保存清单，汇总仍显示在终端。

评估时，谷底频率和深度均取原频率网格上的最小点。全频 MAE 衡量整体拟合。S11 的关键窗口可结合谷深 MAE、P95 和谷底频率误差对比。每个窗口还报告频率误差 ≤ 0.1 GHz 且谷深误差 ≤ 2 dB 的联合达标数，以及仿真谷底 ≤ −40 dB 的样本的谷深 MAE。

```bash
uv run --locked python evaluate.py --run-dir runs/s11_landmarks --data-dir datas --index 12
```

序号从 1 开始。也可用清单中的批次和样本 ID 选择，例如 `--case batch_01 R026`。每组生成两张全频 PNG，例如 `test_case_12_S21.png` 和 `test_case_12_S11.png`。蓝色实线为仿真值，橙色实线为预测值。用 `--output plots/comparison.png` 可指定文件名前缀。

## 5. 预测新几何

使用与训练输入相同的六个列名，`ID` 可省略。每组几何输出一条 S21 和一条 S11 曲线，结果以包含频率和两条曲线 dB 值的长表保存。

```bash
uv run --locked python predict.py --checkpoint runs/s11_landmarks/best.pt \
  --input new_geometries.csv --output runs/s11_landmarks/new_predictions.csv
```
