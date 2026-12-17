# HDR-NVS 消融实验方案：SH 解耦 vs. 全隐特征替换

本文档用于系统验证在 `HDR-NVS_Idea1` 架构中，**用高维隐特征（Latent Features）完全或部分替换球谐函数（SH）**对几何收敛速度、多视角一致性、显存/推理效率以及高光表达能力的影响。

所有命令与代码改动均基于当前仓库结构（`/home/intern/HDR-NVS_Idea1`）与已验证环境（PyTorch 2.2.0+cu121 + gsplat 1.4.0，RTX 4090）设计。

---

## 1. 核心假设 (Hypotheses)

本实验围绕以下三个科学假设展开验证：

*   **H1（几何收敛假设）**：彻底移除 SH 后（全隐特征），早期像素重建梯度必须穿过随机初始化的 2D CNN 才能反传给高斯位置（`xyz`）与不透明度，会导致前期几何收敛变慢、增密/裁剪失衡，更容易出现浮空伪影（Floaters）。
*   **H2（视角一致性假设）**：原生 SH 在 3D 空间逐点计算，天然保证多视角一致；若连基础漫反射色也交由屏幕空间的 2D 卷积解码器合成，模型容易在训练集视角上发生 2D 过拟合，导致新视角漫反射纹理游走或闪烁。
*   **H3（0 阶 SH 甜点假设）**：保留 0 阶 SH（DC 项，仅 3 维）负责锚定几何与基础漫反射，同时移除 1–3 阶 SH（省去 45 维参数），将全部视角相关变化（含镜面高光）统一交由隐特征 + 视角条件解码器建模，有望在**参数量、收敛速度与新视角稳定性**之间取得最佳平衡。

---

## 2. 实验分组与控制变量

### 2.1 三组对照设计

| 实验组 | 模式标识 (`--color-mode`) | 高斯显式颜色 | 隐特征维度 ($C$) | 光栅化总通道 | 解码器输出与融合方式 | 损失函数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Exp A (基准解耦)** | `sh_residual` | 3 阶 SH（48 维 $\to$ 3 维 RGB） | 16 | $3 + 16 = 19$ | 解码高光残差 $I_{specular} \ge 0$，$I_{hdr} = I_{base} + I_{specular}$ | $\mathcal{L}_{recon} + \alpha \mathcal{L}_{reg}$ |
| **Exp B (全隐特征)** | `full_latent` | **无 SH（0 维）** | 32 | $32$ | 直接解码完整线性图 $I_{hdr} \ge 0$（无 $I_{base}$） | 仅 $\mathcal{L}_{recon}$（$\alpha = 0$） |
| **Exp C (0 阶 SH 折中)** | `sh0_residual` | **仅 0 阶 SH（3 维 DC）** | 16 | $3 + 16 = 19$ | 解码视角相关残差 $I_{specular} \ge 0$，$I_{hdr} = I_{base} + I_{specular}$ | $\mathcal{L}_{recon} + \alpha \mathcal{L}_{reg}$ |

> **容量公平性说明**：Exp A 每个高斯体携带 $48 + 16 = 64$ 维外观参数，Exp B 设为 32 维隐特征并将解码器隐藏层宽从 `32` 适当放宽至 `64`（`--decoder-hidden 64`），确保其非线性表达容量不低于 Exp A，避免“欠容量”干扰结论。

### 2.2 严格控制变量

*   **数据集与划分**：统一使用 `/home/intern/HDR-GS/data_hdr/synthetic/dog`，仅加载固定单曝光 `--image-glob '*_3.png'`，保持 `--eval-every 8`（30 训练视角 / 5 留出视角）。
*   **色彩空间**：默认 sRGB 输入转线性空间计算截断与损失。
*   **训练尺度**：
    *   **快速连通性验证（Smoke Test）**：`--max-dimension 128 --iterations 300`（验证代码与梯度无 Bug）。
    *   **正式消融实验（Main Ablation）**：`--max-dimension 400 --iterations 10000 --initial-points 10000 --max-points 200000 --densify-from 500 --densify-until 7000 --densify-interval 100`。
*   **随机性与快照**：固定相同随机种子（如 `--seed 42`），在关键节点保存 checkpoint（`500, 2000, 5000, 10000` 步），用于绘制完整收敛曲线。

---

## 3. 代码最小改动规范

建议在现有代码库中通过新增命令行参数 `--color-mode` 统一支持三种模式，避免维护多套分支：

1.  **`hdr_nvs/gaussian_model.py`**
    *   在 `GaussianModel.__init__` 中接收 `color_mode` 参数。
    *   当 `color_mode == "sh0_residual"` 时，将 `max_sh_degree` 强制锁定为 `0`（禁用 `oneupSHdegree` 升阶）。
    *   当 `color_mode == "full_latent"` 时，不创建或冻结 SH 参数，跳过 `features_dc` / `features_rest` 的优化器注册与增密同步（仅同步 `xyz`, `opacity`, `scale`, `rotation`, `specular_latents`）。
2.  **`hdr_nvs/renderer.py`**
    *   `sh_residual` / `sh0_residual`：沿用现有逻辑，拼接 `[RGB(3), latent(C)]` 送入 `gsplat`，切分后计算 $I_{hdr} = I_{base} + I_{specular}$。
    *   `full_latent`：跳过 SH 转 RGB，直接将 `specular_latents`（`[N, C]`）送入 `gsplat` 光栅化得到 `[1, H, W, C]`；拼接世界坐标逐像素射线后送入解码器，直接将 Softplus 输出作为 $I_{hdr}$（令 $I_{base} = 0$，$I_{specular} = I_{hdr}$ 以便复用日志与导出接口）。
3.  **`hdr_nvs/decoder.py`**
    *   确保初始化逻辑兼容 `full_latent`：在 `sh_residual` 模式下，输出头初始化为约 `0.01`（避免初期残差过大）；在 `full_latent` 模式下，建议将输出头偏置初始化为使 Softplus 初始输出约 `0.25`（中性灰线性亮度），避免第 1 步全黑导致梯度微弱。
4.  **`hdr_nvs/checkpoint.py` & `train.py`**
    *   将 `color_mode` 和 `decoder_hidden` 写入 `config.json` 与 checkpoint 元数据，保证 `render.py` 和断点续训能自动识别模式。
    *   `full_latent` 模式下强制将正则权重 `alpha` 置为 `0.0`。

---

## 4. 执行命令

设置统一环境变量：

```bash
cd /home/intern/HDR-NVS_Idea1
PY=/home/intern/miniconda3/envs/instanthdr/bin/python
DATA=/home/intern/HDR-GS/data_hdr/synthetic/dog
```

### 4.1 正式消融训练（10,000 步）

**Exp A：基准解耦（3 阶 SH + 16 维 Latent）**

```bash
OMP_NUM_THREADS=2 "$PY" train.py \
  --source "$DATA" --output outputs/ablation_expA_sh3 \
  --image-glob '*_3.png' --color-mode sh_residual \
  --latent-dim 16 --decoder-hidden 32 --alpha 0.05 \
  --max-dimension 400 --initial-points 10000 --max-points 200000 \
  --iterations 10000 --densify-from 500 --densify-until 7000 \
  --densify-interval 100 --save-every 2500 --log-every 50
```

**Exp B：全隐特征替换（无 SH + 32 维 Latent）**

```bash
OMP_NUM_THREADS=2 "$PY" train.py \
  --source "$DATA" --output outputs/ablation_expB_full_latent \
  --image-glob '*_3.png' --color-mode full_latent \
  --latent-dim 32 --decoder-hidden 64 --alpha 0.0 \
  --max-dimension 400 --initial-points 10000 --max-points 200000 \
  --iterations 10000 --densify-from 500 --densify-until 7000 \
  --densify-interval 100 --save-every 2500 --log-every 50
```

**Exp C：极简折中（0 阶 SH + 16 维 Latent）**

```bash
OMP_NUM_THREADS=2 "$PY" train.py \
  --source "$DATA" --output outputs/ablation_expC_sh0 \
  --image-glob '*_3.png' --color-mode sh0_residual \
  --latent-dim 16 --decoder-hidden 32 --alpha 0.05 \
  --max-dimension 400 --initial-points 10000 --max-points 200000 \
  --iterations 10000 --densify-from 500 --densify-until 7000 \
  --densify-interval 100 --save-every 2500 --log-every 50
```

### 4.2 留出视角评估与连续轨迹渲染

对三组实验的最终 checkpoint 分别执行留出视角渲染与自定义平滑轨迹渲染（用于检查新视角闪烁）：

```bash
for EXP in ablation_expA_sh3 ablation_expB_full_latent ablation_expC_sh0; do
  OMP_NUM_THREADS=2 "$PY" render.py \
    --checkpoint "outputs/${EXP}/checkpoint_010000.pt" \
    --output "outputs/${EXP}/test_renders"

  OMP_NUM_THREADS=2 "$PY" render.py \
    --checkpoint "outputs/${EXP}/checkpoint_010000.pt" \
    --cameras outputs/validation/novel_cameras.json \
    --output "outputs/${EXP}/novel_renders"
done
```

---

## 5. 评测指标与记录模板

实验完成后，将三组数据填入下表，用于组会汇报与论文消融章节：

### 5.1 定量对比表（线性 RGB 空间）

| 指标 | Exp A (`sh_residual`) | Exp B (`full_latent`) | Exp C (`sh0_residual`) | 重点观测目标 |
| :--- | :---: | :---: | :---: | :--- |
| 留出 PSNR @ 500 步 (dB) | - | - | - | 验证 **H1**（早期几何收敛速度） |
| 留出 PSNR @ 2,500 步 (dB) | - | - | - | 观察增密期稳定性 |
| 留出 PSNR @ 10,000 步 (dB) | - | - | - | 最终重建精度 |
| 留出 SSIM @ 10,000 步 | - | - | - | 结构保真度 |
| 训练集 PSNR @ 10,000 步 (dB) | - | - | - | 对比留出 PSNR，计算 **过拟合差值**（验证 **H2**） |
| 最终高斯数量 | - | - | - | 观察是否因梯度噪声导致异常增密 |
| 峰值显存 (GB) | - | - | - | 评估显存收益 |
| 训练速度 (ms/iter) | - | - | - | 评估计算开销 |
| 推理帧率 (FPS) | - | - | - | 评估实时渲染能力 |
| 预测 HDR P99 / Max | - | - | - | 观察高光数值分布是否发散 |

### 5.2 定性核查清单（肉眼检查）

*   **几何与浮空伪影**：放大留出视角边缘与背景，检查 Exp B 是否比 Exp A/C 存在更多半透明噪点或空洞。
*   **漫反射稳定性**：将 `novel_renders` 合成视频连续播放，观察相机平移/旋转时，物体非高光表面的纹理是否出现“果冻感”或逐帧闪烁。
*   **高光分离度**（Exp A vs. Exp C）：分别可视化 $I_{base}$ 和 $I_{specular}$，确认 Exp C 在去掉 1–3 阶 SH 后，解码器是否干净地接管了所有视角相关反光而未污染暗部。

---

## 6. 结论判定与下一步决策树

根据实验结果，按以下逻辑决定下一阶段（接入 2D HDR 先验伪监督）的主干架构：

1.  **若 Exp B 前期收敛显著落后或新视角明显闪烁，且 Exp A / Exp C 表现稳定**：
    *   证实 **H1 / H2**，证明显式 SH 对 3D 几何锚定和视角一致性不可或缺；将此结果直接作为论文中**“为何采用特征解耦而非纯延迟神经渲染”**的核心消融证据。
2.  **若 Exp C 在 PSNR/SSIM 与新视角稳定性上逼近甚至超过 Exp A，且显存/速度占优**：
    *   证实 **H3**，将主干架构升级为 **0 阶 SH + 高维隐特征**，简化参数结构后再接入 IntrinsicHDR 等 2D 伪监督分支。
3.  **若 Exp B 意外在全指标上打平或超越 Exp A**：
    *   说明高维隐特征 + 世界坐标射线足以独立撑起 3D 几何与外观；可进一步尝试在纯隐空间直接引入预训练 VAE 先验（过渡到完整的 Latent HDR 3DGS）。