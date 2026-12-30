# RDL 对准偏差的 S 参数预测

输入上下两层 RDL 的 X、Y 平移和旋转角，输出训练频率网格上的 S21、S11 幅值曲线，单位为 dB。下面的流程使用一阶段联合训练和 S11 谷深注意力。已有 PCA 权重时，也可以使用文末的两阶段流程。

![谷深注意力模型的前向传播结构图](docs/figures/depth-attention-architecture.svg)

图 1　`depth-attention` 的前向传播。共享骨干连接全频 PCA 分支和 S11 谷底分支。Transformer 为每个窗口提供一个谷深修正量，单谷解码器据此重建并拼接 S11 曲线。
```text
上下 RDL 的 X、Y、Angle [B,6]
    │
    ▼
标准化 x [B,6] → 共享 MLP 6→64→64 → h [B,64]
    │                               │
    │                               ├─ S21 头 64→32→8
    │                               │      └─ PCA 解码 → S21 [B,600]
    │                               │
    │                               └─ S11 头 64→32→48
    │                                      └─ PCA 解码 → S11 基线 [B,600]
    │                                                            │
    └─ 拼入 h                                                    │
        ├─ 每个窗口一个 MLP 70→32→14                             │
        │      └─ 位置 f₀、深度 d、左右各 6 个形状参数             │
        │                       │                                │
        └─ 6 个几何 token + 1 个特征 token + 4 个窗口 token       │
               ↓                │                                │
           Transformer          │                                │
           1 层、4 头、宽度 32   │                                │
               ↓                │                                │
           每个窗口的 Δd ────→ d + Δd                            │
                                │                                │
                                └─────────→ 单谷解码器 ←──────────┘
                                                   │
                                                   ▼
                                      重建 4 个窗口并拼回 S11 [B,600]
```

## 1. 安装依赖

在仓库根目录用 [uv](https://docs.astral.sh/uv/) 安装锁定的依赖。项目要求 Python 3.10 或以上。

```bash
uv sync --locked
```

Linux x86_64 使用 PyTorch 的 CUDA 12.8 构建，配置见 [pyproject.toml](pyproject.toml)。

## 2. 准备数据

每批数据的三个 CSV 放在同一目录，文件名使用相同的后缀。数据加载器从 `--data-dir` 指定的位置递归查找批次。

```text
datas/
└── batch_01/
    ├── Input_1.csv
    ├── S21_1.csv
    └── S11_1.csv
```

`Input_*.csv` 的平移单位为 µm，旋转角单位为度，表头为

```csv
ID,TopX_um,TopY_um,TopAngle_deg,BotX_um,BotY_um,BotAngle_deg
```

`S21_*.csv` 和 `S11_*.csv` 的响应值为 dB，频率列名形如

```csv
ID,0.1GHz_dB,0.2GHz_dB,0.3GHz_dB
```

每行代表一组几何。三个文件按批内 `ID` 对齐，所有响应文件使用相同的严格递增频率网格。相同几何和曲线的重复记录会合并。谷底头要求至少一个频率窗口覆盖完整，且该窗口在所有训练曲线中的最低点都位于窗口内部，两侧分别单调。数据和运行产物目录 `datas/`、`runs/` 均由 Git 忽略。

## 3. 一阶段联合训练

```bash
uv run --locked python train_valleys.py --from-scratch --data-dir datas \
  --landmark-head depth-attention --valley-loss base --pca-anchor-weight 0.1 \
  --val-size 50 --test-size 50 --epochs 400 --seed 42 \
  --device auto --out-dir runs/joint_attention
```

这条命令从随机初始化开始，同时训练共享 MLP、两个 PCA 系数头和 S11 谷底头。输入标准化、平均曲线和 PCA 基只从训练集计算。示例用权重 `0.1` 额外监督 S11 的 PCA 基线曲线。

- **数据划分** 按批次比例抽取 50 组验证、50 组测试，其余用于训练。去重后有 500 组时，划分为 400/50/50。要复用同一划分，传入 `--split-file runs/baseline/split.csv`。
- **设备与输出** `--device auto` 优先使用 CUDA，否则使用 CPU。每次训练使用一个新的 `--out-dir`。
- **可调项** `--s21-components`、`--s11-components` 调整 PCA 分量数，默认分别为 8 和 48。每个通道的上限为训练样本数减一和频点数中的较小值。`--s21-loss-weight` 调整 S21 曲线损失权重，默认为 1。

| 运行产物 | 内容 |
| --- | --- |
| `best.pt` | 按验证集选出的完整权重，包含预处理、频率网格和谷底窗口 |
| `split.csv` | 训练、验证、测试样本清单 |
| `history.csv` | 每轮训练损失、验证得分和学习率 |
| `metrics.json` | 验证集与测试集的全频和谷底指标 |
| `test_predictions.csv` | 测试样本在每个频点的预测值和仿真值 |

## 4. 评估并画图

运行时使用与训练时同一层级的 `--data-dir`，这样 `split.csv` 中的相对批次路径可以正确匹配。

```bash
uv run --locked python evaluate.py --run-dir runs/joint_attention --data-dir datas --list-cases
uv run --locked python evaluate.py --run-dir runs/joint_attention --data-dir datas --index 12
```

`--list-cases` 输出测试样本清单和各样本的全频 MAE，并在终端显示整个测试集的指标。每个谷底窗口还报告频率误差、谷深误差的 MAE 与 P95、额外谷数量，以及频率误差 ≤ 0.1 GHz 且谷深误差 ≤ 2 dB 的联合达标数。位置和深度均从原始频率网格上的最小点读取。

`--index 12` 选取清单中从 1 开始计数的第 12 组，生成 `test_case_12_S21.png` 和 `test_case_12_S11.png`。两张图分别显示 S21 和 S11 的全频对比，蓝色实线为仿真，橙色实线为预测。也可用批次和 ID 选择，例如 `--case batch_01 R026`。默认保存到运行目录，可用 `--output plots/comparison.png` 指定路径和文件名前缀。

## 5. 预测新几何

准备一个与输入文件使用相同六个几何列名的 `new_geometries.csv`，其中 `ID` 可省略。

```bash
uv run --locked python predict.py --checkpoint runs/joint_attention/best.pt \
  --input new_geometries.csv --output runs/joint_attention/new_predictions.csv
```

输出长表包含每组几何、`Freq_GHz`、`S21_dB` 和 `S11_dB`。每次使用新的输出文件名。

## 网络前向传播

下面以 `depth-attention` 为例。`B` 是批大小，`F` 是频点数，`K` 是启用的 S11 谷底窗口数。候选 S11 窗口为 8–15、25–31、39–45、50–57 GHz。

```python
def forward(x):                                         # [B, 6]
    x = standardize(x)
    h = backbone(x)                                     # [B, 64], MLP 6 → 64 → 64
    s21 = s21_head(h) @ pca21 + mean21                  # [B, F], 头 64 → 32 → 8
    s11_base = s11_head(h) @ pca11 + mean11              # [B, F], 头 64 → 32 → 48

    z = cat([x, h], dim=-1)                              # [B, 70]
    p = stack([head(z) for head in window_mlps], dim=1)   # [B, K, 14], 各 70 → 32 → 14
    geometry = embed_geometry(x)                        # [B, 6, 32]
    context = project(h)[:, None, :]                     # [B, 1, 32]
    queries = window_queries[None].expand(B, -1, -1)      # [B, K, 32]
    tokens = cat([geometry, context, queries], dim=1)     # [B, 7 + K, 32]
    delta = depth_readout(encoder(tokens)[:, -K:])        # [B, K, 1]
    depth = p[..., 1:2] + delta
    s11 = reconstruct_windows(s11_base, p[..., :1], depth, p[..., 2:])
    return stack([s21, s11], dim=1)                       # [B, 2, F]
```

每个窗口的 14 个参数包含谷底位置、谷深、左右各 6 个形状参数。编码器用一层 4 头 Transformer 处理 6 个几何 token、1 个基线特征 token 和 `K` 个窗口查询。每个查询只输出一个谷深修正量。

重建时，S11 窗口的两个端点取自 PCA 基线。谷底和端点从 dB 转换到线性功率，两侧各用 6 个非负权重生成从谷底向端点单调上升的曲线。再转回 dB 采样并拼接到全频曲线，窗口内最多一个谷。S21 全频和 S11 窗口外的结果来自 PCA 基线。 [网络与解码实现](model.py)

## 损失函数

`--valley-loss base` 使用以下四项。它们都使用 Smooth L1，`beta=0.5`。

| 损失项 | 权重 | 计算方式 |
| --- | --- | --- |
| 全频曲线 | 1 | dB 误差按通道尺度归一化。陷波频带内的频点权重是带外的两倍 |
| 谷底局部 | 0.02 | 对齐仿真谷底及左右相邻点，按 1:2:1 加权 |
| 谷底频率 | 0.025 | 仿真谷底附近三个点在功率域做二次插值，位置误差除以 0.1 GHz |
| 谷深 | 0.02 | 预测和仿真各自在原频率网格上取最低 dB 值，误差除以 3 dB |

最佳权重由验证集的谷底频率 MAE、谷深 MAE 与 S11 全频 MAE 的组合指标选出。用 `--valley-loss tail` 可额外加权每个窗口中谷深误差最大的四分之一工况，用 `--valley-loss joint` 可增加频率和谷深联合达标的可微损失。 [训练实现](train_valleys.py)

## 两阶段训练与结构对照

两阶段先训练 PCA 基线，再冻结共享骨干和 PCA 头，训练谷底头。`--base-run` 读取基线运行目录的 `best.pt` 和 `split.csv`。训练后用 `runs/s11_landmarks` 作为评估目录。

```bash
uv run --locked python train.py --data-dir datas --device auto --out-dir runs/baseline
uv run --locked python train_valleys.py --base-run runs/baseline \
  --data-dir datas --device auto --landmark-head depth-attention --valley-loss base \
  --out-dir runs/s11_landmarks
```

基线训练默认加入权重为 0.02 的 S11 谷底局部损失，并约束符合条件的窗口为单谷。可用 `--s11-local-weight` 调整权重。

两种训练模式都可用 `--landmark-head` 切换下列结构。

| 选项 | 谷底头 |
| --- | --- |
| `depth-attention` | 分窗口 MLP 加 Transformer 谷深修正 |
| `shared-linear` | 从共享 64 维特征线性输出所有窗口参数 |
| `mlp` | 共享 MLP 输出所有窗口参数 |
| `window-mlp` | 每个窗口一个独立 MLP |
| `attention` | Transformer 输出全部窗口参数 |
| `depth-mlp` | 用参数量接近的 MLP 替代谷深修正 Transformer |
