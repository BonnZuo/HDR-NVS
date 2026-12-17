# 循环隐空间解码器（ConvGRU + Log-EV）小规模验证实验设计文档

本文档用于指导在 `HDR-NVS_Idea1` 代码库中实现并验证 **Recurrent Latent Exposure Extension（循环隐空间曝光扩展）** 模块。核心改动是将单步线性残差解码器（CNN + Softplus）升级为基于 **ConvGRU** 与 **对数曝光空间（Log-EV）** 的多步渐进解码器。

---

## 1. 验证目标与结论边界

在正式接入 2D HDR 先验（如 RecurrentHDR / IntrinsicHDR）做逐档位蒸馏之前，本次小规模验证聚焦于以下 4 个工程与算法核心问题：

1. **数值稳定性**：验证乘法形式的 $\exp(\Delta e^{(t)})$ 在反向传播和增密过程中是否会出现梯度爆炸或 `NaN/Inf`。
2. **渐进单调性**：验证隐藏状态 $h^{(t)}$ 随循环步数 $t=1 \dots K$ 演进时，高光区域的亮度是否呈现出平滑、可控的逐级扩展，而非一步拉满或震荡。
3. **梯度穿透能力**：验证深层循环步（如 $t=3$）的梯度能否无衰减地回传到 3D 高斯的 `specular_latents` 与几何参数。
4. **开销评估**：量化在 RTX 4090 上引入 $K=3$ 步 ConvGRU 带来的显存增量与单步耗时（ms/iter）。

> **验证边界说明**：本阶段仍使用单曝光 `clamp(0, 1)` 监督，不包含 2D HDR 伪真值。因此，本验证**不用于证明 HDR 绝对强度准确**，而是用于确认“循环隐空间 + Log-EV”引擎的稳定性与可训练性，为下一阶段的**逐档位蒸馏（Step-wise Distillation）**铺平道路。

---

## 2. 核心数学建模与网络结构

### 2.1 初始化 ($t = 0$)
由 `gsplat` 多通道光栅化输出基础线性图 $I_{base} \in \mathbb{R}^{1 \times 3 \times H \times W}$ 与 2D 潜特征图 $F_{latent} \in \mathbb{R}^{1 \times C \times H \times W}$：

* **初始线性辐射图**：为避免暗部乘法增益失效或数值下溢，做极小正数截断：
  $$ I^{(0)} = \max(I_{base}, \epsilon), \quad \epsilon = 10^{-4} $$
* **初始隐藏状态**：将 $F_{latent}$ 通过一层 $1 \times 1$ 卷积映射到 ConvGRU 隐藏维度 $H_d$（默认 $H_d = 32$）：
  $$ h^{(0)} = \text{Conv}_{1\times 1}(F_{latent}) $$

### 2.2 逐档位循环扩展 ($t = 1, \dots, K$，默认 $K = 3$)

每一步循环执行以下四个操作：

1. **动态软饱和掩码（Progressive Soft Mask）**
   为了防止未饱和的暗部被反复放大，同时保证梯度可微，计算当前亮度是否接近或超过第 $t$ 步的激活阈值 $\tau_t$：
   $$ Y^{(t-1)} = \max_{c \in \{R,G,B\}} I_c^{(t-1)} $$
   $$ M_{sat}^{(t-1)} = \sigma\Big(s \cdot \big(Y^{(t-1)} - \tau_t\big)\Big) $$
   * 建议锐度系数 $s = 10.0$。
   * 建议阈值策略：固定软阈值 $\tau_t = 0.85$（用于小规模验证），或递增阈值 $\tau_t = 0.85 \cdot 2^{t-1}$（使高步数仅聚焦于极亮核心）。

2. **对数域特征输入与 ConvGRU 状态更新**
   将当前图像压回对数域 $\tilde{I}^{(t-1)} = \log(1 + I^{(t-1)})$，防止大数值 HDR 直接冲击卷积层，再与软掩码、世界坐标逐像素射线 $\mathbf{d} \in \mathbb{R}^{1 \times 3 \times H \times W}$ 拼接：
   $$ x^{(t)} = \text{Concat}\big(\tilde{I}^{(t-1)},\; M_{sat}^{(t-1)},\; \mathbf{d}\big) \in \mathbb{R}^{1 \times 7 \times H \times W} $$
   通过共享权重的轻量级 **ConvGRUCell**（$3 \times 3$ 卷积核）更新隐藏状态：
   $$ z^{(t)} = \sigma\Big(\text{Conv}_z\big([h^{(t-1)}, x^{(t)}]\big)\Big) $$
   $$ r^{(t)} = \sigma\Big(\text{Conv}_r\big([h^{(t-1)}, x^{(t)}]\big)\Big) $$
   $$ \tilde{h}^{(t)} = \tanh\Big(\text{Conv}_h\big([r^{(t)} \odot h^{(t-1)}, x^{(t)}]\big)\Big) $$
   $$ h^{(t)} = (1 - z^{(t)}) \odot h^{(t-1)} + z^{(t)} \odot \tilde{h}^{(t)} $$

3. **有界 Log-EV 增量预测（防溢出关键设计）**
   直接对无界输出取 $\exp(\cdot)$ 极易在训练初期引发 `Inf`。因此将每一步的最大曝光增量限制在 $E_{max}$ 档 EV 内（例如 $E_{max} = 2.0$ EV，对应自然对数上限 $e_{max} = E_{max} \cdot \ln 2 \approx 1.386$）：
   $$ \Delta e^{(t)} = e_{max} \cdot \sigma\big(\text{ConvHead}(h^{(t)})\big) \in (0, e_{max})^{1 \times 3 \times H \times W} $$
   * **初始化技巧**：将 `ConvHead` 的偏置（bias）初始化为 `-3.0`，权重保持小随机非零值，确保初始 $\Delta e^{(t)} \approx 0.06$（约 $+0.09$ EV），既避免第 1 步过曝截断，又保证梯度顺畅回传。

4. **乘法曝光扩展**
   $$ I^{(t)} = I^{(t-1)} \cdot \exp\big(\Delta e^{(t)} \odot M_{sat}^{(t-1)}\big) $$

最终输出 $I_{hdr} = I^{(K)}$，同时保留中间序列 $\{I^{(1)}, \dots, I^{(K)}\}$ 与 $\{\Delta e^{(1)}, \dots, \Delta e^{(K)}\}$ 供损失计算和可视化诊断使用。

---

## 3. 损失函数适配

1. **LDR 重建损失**：保持不变，在最终输出上计算截断：
   $$ I_{pred\_ldr} = \text{Clamp}(I^{(K)}, 0, 1) $$
   $$ \mathcal{L}_{recon} = (1 - \lambda)\mathcal{L}_1(I_{pred\_ldr}, I_{gt\_ldr}) + \lambda\big(1 - \text{SSIM}(I_{pred\_ldr}, I_{gt\_ldr})\big) $$

2. **逐步掩码曝光正则化（Step-wise Masked EV Regularization）**
   在真实 LDR 的未饱和区域（$M_{non\_sat} = 1$），直接惩罚每一步预测的 Log-EV 增量，强迫非过曝区的乘法因子严格趋近于 $\exp(0) = 1$：
   $$ \mathcal{L}_{reg\_ev} = \frac{1}{K} \sum_{t=1}^{K} \text{mean}\big(M_{non\_sat} \odot \Delta e^{(t)}\big) $$

3. **总损失**：
   $$ \mathcal{L}_{total} = \mathcal{L}_{recon} + \alpha \mathcal{L}_{reg\_ev} $$
   *(建议初始 $\alpha = 0.05$)*

---

## 4. 代码改动清单（Codex 实现指引）

在现有仓库 `/home/intern/HDR-NVS_Idea1` 中，仅需新增配置分支，不破坏原有 `cnn` 模式：

| 文件 | 改动内容 |
| --- | --- |
| `hdr_nvs/decoder.py` | 新增 `ConvGRUCell` 与 `RecurrentLogEVDecoder(latent_dim, hidden_dim, steps, max_step_ev, sat_threshold)`。`forward(base_rgb, latent_map, view_rays)` 返回字典：`{"hdr": I_K, "hdr_steps": [...], "delta_ev_steps": [...], "masks": [...]}`。 |
| `hdr_nvs/renderer.py` | 根据 `decoder_type` 分发调用：若为 `cnn` 保持 `base + specular`；若为 `recurrent_logev` 直接调用 `RecurrentLogEVDecoder`，并把 `hdr_steps` 和 `delta_ev_steps` 透传到渲染输出字典。 |
| `hdr_nvs/losses.py` | 当存在 `delta_ev_steps` 时，使用 $\mathcal{L}_{reg\_ev}$ 替代原有的 `mean(M * I_specular)`。 |
| `train.py` & `checkpoint.py` | 新增 CLI 参数：`--decoder-type {cnn, recurrent_logev}`、`--recurrent-steps 3`、`--max-step-ev 2.0`、`--soft-sat-threshold 0.85`。写入 `config.json` 与 checkpoint 校验。 |
| `render.py` | 当检测到 `recurrent_logev` 时，额外导出每一步的色调映射图 `*_step{t}_tonemapped.png` 与曝光增量热力图 `*_step{t}_ev.png`，用于肉眼核查渐进扩展效果。 |
| `tests/test_core.py` | 新增 3 项单元测试（见第 5.1 节）。 |

---

## 5. 小规模验证实验流程

设置统一环境变量：

```bash
cd /home/intern/HDR-NVS_Idea1
PY=/home/intern/miniconda3/envs/instanthdr/bin/python
DATA=/home/intern/HDR-GS/data_hdr/synthetic/dog
```

### 5.1 第一步：单元测试验证（必须 100% 通过）

在 `tests/test_core.py` 中补充以下测试并运行：
1. **单调性与数值边界测试**：验证 $I^{(K)} \ge \dots \ge I^{(1)} \ge I^{(0)}$ 逐像素成立，且极端大输入下无 `NaN/Inf`。
2. **多步梯度反传测试**：仅对最终 $I^{(K)}$ 计算标量 Loss，验证 `ConvGRUCell`、`ConvHead`、`specular_latents` 以及 `base_rgb` 的梯度均有限且非零。
3. **Checkpoint 往返一致性**：保存与恢复 `RecurrentLogEVDecoder` 后，同一视角推理结果逐元素一致。

```bash
OMP_NUM_THREADS=2 "$PY" -m unittest discover -s tests -v
```

### 5.2 第二步：300 步快速烟雾测试（128px）

先在低分辨率下验证全链路无报错、显存正常且 Loss 稳定下降：

```bash
OMP_NUM_THREADS=2 "$PY" train.py \
  --source "$DATA" --output outputs/pilot_recurrent_smoke \
  --image-glob '*_3.png' --decoder-type recurrent_logev \
  --recurrent-steps 3 --max-step-ev 2.0 --soft-sat-threshold 0.85 \
  --latent-dim 16 --decoder-hidden 32 --alpha 0.05 \
  --max-dimension 128 --initial-points 3000 --max-points 6000 \
  --iterations 300 --densify-from 40 --densify-until 220 \
  --densify-interval 20 --save-every 150 --log-every 10
```

### 5.3 第三步：3,000 步小规模三组对照实验（256px）

在 256 分辨率、3,000 步尺度下（单组在 RTX 4090 上仅需数分钟），设置三组对照以**解耦“Log-EV 表达”与“循环步数 $K$”各自的贡献**：

* **Pilot A（基线）**：原生单步加法 CNN（`--decoder-type cnn`）。
* **Pilot B（仅 Log-EV，无循环）**：`--decoder-type recurrent_logev --recurrent-steps 1 --max-step-ev 6.0`（同样最大 6 EV 跨度，但一步完成）。
* **Pilot C（完整 ConvGRU + Log-EV）**：`--decoder-type recurrent_logev --recurrent-steps 3 --max-step-ev 2.0`（分 3 步，每步最多 +2 EV）。

执行命令模板（以 Pilot C 为例，A/B 仅替换 decoder 参数和输出目录）：

```bash
OMP_NUM_THREADS=2 "$PY" train.py \
  --source "$DATA" --output outputs/pilot_C_rec3_logev \
  --image-glob '*_3.png' --decoder-type recurrent_logev \
  --recurrent-steps 3 --max-step-ev 2.0 --soft-sat-threshold 0.85 \
  --latent-dim 16 --decoder-hidden 32 --alpha 0.05 \
  --max-dimension 256 --initial-points 5000 --max-points 50000 \
  --iterations 3000 --densify-from 200 --densify-until 2000 \
  --densify-interval 100 --save-every 1500 --log-every 50
```

训练完成后导出留出视角及逐级扩展可视化：

```bash
for EXP in pilot_A_cnn pilot_B_rec1_logev pilot_C_rec3_logev; do
  OMP_NUM_THREADS=2 "$PY" render.py \
    --checkpoint "outputs/${EXP}/checkpoint_003000.pt" \
    --output "outputs/${EXP}/test_renders"
done
```

---

## 6. 诊断指标与通过标准（Go / No-Go Criteria）

### 6.1 定量记录表

| 观测指标 | Pilot A (`cnn`) | Pilot B (`K=1, Log-EV`) | Pilot C (`K=3, ConvGRU+Log-EV`) | 预期行为 |
| --- | :---: | :---: | :---: | --- |
| 留出 LDR PSNR (dB) | - | - | - | Pilot C 不低于 Pilot A（差距在 $\pm 0.3$ dB 内） |
| 留出 LDR SSIM | - | - | - | 与 Pilot A 持平或略优 |
| 未饱和区平均 $\Delta e$ | N/A | - | - | 严格收敛至 $< 0.02$（无暗部污染） |
| 逐步 HDR Max ($I^{(0)} \to I^{(1)} \to I^{(2)} \to I^{(3)}$) | - | - | - | 呈现平滑递增，不出现剧烈跳变 |
| 训练中 `NaN / Inf` 次数 | 0 | 0 | 0 | **必须为 0** |
| 峰值显存 (GB) | - | - | - | Pilot C 显存增量 $< 2$ GB |
| 单步耗时 (ms/iter) | - | - | - | 可接受范围（预计增加 15%–35%） |

### 6.2 通过标准（进入下一阶段的条件）

满足以下全部条件即可判定本次小规模验证**通过（Go）**，随后直接进入“接入 2D HDR 先验做逐档位蒸馏（Step-wise Distillation）”阶段：

1. **零数值异常**：3,000 步全过程无 `NaN/Inf`，梯度范数平稳。
2. **暗部零泄漏**：留出视角的未饱和区域平均曝光增量 $\Delta e < 0.02$，说明软掩码与 $\mathcal{L}_{reg\_ev}$ 有效锁死了暗部。
3. **高光逐级激活**：查看 `*_step{1,2,3}_ev.png` 热力图，确认高光增量集中在真实过曝区域（如灯源、反光高光点），且 $t=1 \to 3$ 呈现出合理的层次扩展。
4. **LDR 精度无退化**：Pilot C 的留出 LDR PSNR/SSIM 与基线 Pilot A 基本持平或更优。