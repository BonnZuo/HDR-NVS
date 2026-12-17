# RecurrentHDR 逐档位伪监督蒸馏与 HDR 评测实现文档

**目标**：将现成的 2D **RecurrentHDR**（*Recurrent Dynamic Range Extension*）先验接入 `/home/intern/HDR-NVS_Idea1` 的 `RecurrentLogEVDecoder`（ConvGRU + Log-EV）管线，利用 RecurrentHDR 天然输出**逐档位递增序列**的特性，与 3DGS 的 $K$ 步循环隐空间解码器进行**一对一逐档位蒸馏（Step-wise Progressive Distillation）**，并引入跨视角共识加权与真实 HDR（EXR）定量评测。

---

## 1. 核心架构对齐逻辑

与单步 2D 模型不同，RecurrentHDR 本身是按步数逐步扩展动态范围的循环网络，与当前的 `RecurrentLogEVDecoder`（默认 $K=3$，`max_step_ev=2.0`）在结构上天然同构：

```text
[离线预处理 - 仅训练集]
  GT LDR (*_3.png) -> RecurrentHDR (K 步推理)
                   -> 伪 HDR 序列 {T^(1), T^(2), ..., T^(K)}
                   -> 未饱和区中位数尺度对齐 -> {T_tilde^(1), ..., T_tilde^(K)}

[在线联合训练]
  3DGS + specular_latents -> gsplat -> I_base, F_latent
                                    -> RecurrentLogEVDecoder (K 步)
                                    -> 预测序列 {I^(1), I^(2), ..., I^(K)}

  监督信号：
  1. LDR 重建损失 L_recon：clamp(I^(K), 0, 1) vs GT LDR（全图）
  2. 未饱和正则 L_reg：惩罚未饱和区 M=1 的各步 Delta_e（沿用现有实现）
  3. 逐档位蒸馏损失 L_distill：在饱和区 (1-M) 上，逐一对齐 I^(t) 与 T_tilde^(t)
     + 中后期开启跨视角共识加权 W_cons，抑制 2D 先验的视角闪烁
```

---

## 2. 模块设计与代码改动规范

### 2.1 离线伪先验导出与目录约定 (`scripts/prepare_recurrent_hdr_priors.py`)

* **严禁数据泄漏**：只对训练集视角运行 RecurrentHDR 推理，留出视角（held-out）不参与任何伪标签生成或读取。
* **缓存目录结构**：

```text
<prior_dir>/
  <image_stem>/
    step_1.npy   # float32 线性 RGB, [H, W, 3]
    step_2.npy
    step_3.npy
```

*(若某次实验仅提供最终单张 `final.npy`，读取器需支持自动回退：通过 $\text{clamp}(T_{\text{final}}, 0, 2^{t \cdot E_{\max}})$ 构造中间步目标，便于开展消融对照。)*

* **未饱和区尺度对齐（Scale Alignment）**：
  在 `hdr_nvs/data.py` 加载每个视角的 $T^{(t)}$ 时，在线性空间取真实 LDR 处于 $[0.05, 0.85]$ 的像素集合 $\Omega$，计算标量对齐系数：

$$
s_t = \text{median}_{p \in \Omega} \left( \frac{I_{\text{gt\_ldr}}(p)}{\max(T^{(t)}(p), 10^{-6})} \right), \quad \tilde{T}^{(t)} = s_t \cdot T^{(t)}
$$

  这能保证伪 HDR 在未饱和区与线性 $I_{\text{gt\_ldr}}$ 基准严格一致，避免饱和边界断层。若某视角 $\Omega$ 为空，则回退为 $s_t = 1.0$。

### 2.2 逐档位对数域蒸馏与共识加权 (`hdr_nvs/losses.py`)

在 `hdr_nvs/losses.py` 中新增 `compute_stepwise_hdr_distill_loss(...)`：

1. **饱和区域掩码**：沿用现有未饱和掩码 $M \in \{0, 1\}$（线性阈值约 $0.890005$），取饱和区 $M_{\text{sat}} = 1 - M$。
2. **对数域鲁棒损失（Charbonnier）**：
   在线性高光区（数值可达 $10 \sim 100+$）直接计算 L1 容易引发梯度爆炸，统一转换到 $\log(1 + I)$ 空间计算残差：

$$
r^{(t)} = \log(1 + I^{(t)}) - \log(1 + \tilde{T}^{(t)})
$$

$$
\rho(r) = \sqrt{r^2 + \epsilon^2} - \epsilon \quad (\epsilon = 10^{-3})
$$

3. **跨视角共识加权（Multi-View Consensus Weighting）**：
   * 当 `step < consensus_start_step`（建议 `2000`）时，权重 $W_{\text{cons}}^{(t)} \equiv 1.0$。
   * 当 `step >= consensus_start_step` 后，利用 `detach()`（即 stop-gradient，记为 $\text{sg}(\cdot)$）后的当前 3D 渲染共识压制 2D 离群闪烁：

$$
W_{\text{cons}}^{(t)} = \text{clamp}\Big(\exp\big(-\gamma \cdot |\log(1 + \text{sg}(I^{(t)})) - \log(1 + \tilde{T}^{(t)})|\big),\; w_{\min},\; 1.0\Big)
$$

   *(建议 $\gamma = 1.5,\; w_{\min} = 0.1$)*。

4. **逐档位加权聚合**：

$$
\mathcal{L}_{\text{distill}} = \sum_{t=1}^{K} w_t \cdot \frac{\sum \big(M_{\text{sat}} \odot W_{\text{cons}}^{(t)} \odot \rho(r^{(t)})\big)}{\sum M_{\text{sat}} + 10^{-6}}
$$

   * 若当前视角没有饱和像素（$\sum M_{\text{sat}} = 0$），该项直接返回 $0.0$。
   * 默认步权重 $w_t$：递增权重 `[0.2, 0.3, 0.5]`（或均匀权重 `[1/3, 1/3, 1/3]`），确保最终步精度最高同时每一步都有稳定梯度。

5. **总损失**：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \alpha \mathcal{L}_{\text{reg}} + \beta \mathcal{L}_{\text{distill}}
$$

   *(建议 $\beta = 0.1$；在 `step <= decoder_warmup_steps` 期间强制跳过 $\mathcal{L}_{\text{distill}}$)*。

### 2.3 CLI 参数与 Checkpoint 兼容 (`train.py`, `hdr_nvs/checkpoint.py`)

在 `train.py` 中新增以下可选参数（默认关闭，完全兼容现有无先验训练）：

* `--prior-dir`：离线伪 HDR 缓存目录路径（默认 `None`，为 `None` 时不启用蒸馏）。
* `--prior-mode`：`stepwise`（默认，逐档位对齐）或 `final_only`（仅用最后一步 $T^{(K)}$ 监督 $I^{(K)}$，用于消融）。
* `--distill-weight`：$\beta$，默认 `0.1`。
* `--step-weights`：逗号分隔的每步权重，默认 `0.2,0.3,0.5`。
* `--consensus-start-step`：开启跨视角共识加权的步数，默认 `2000`（设为 `0` 表示禁用）。
* `--consensus-gamma`：$\gamma$，默认 `1.5`。

所有新参数写入 `config.json` 与 checkpoint 配置中，旧 checkpoint 缺失这些字段时自动回退为禁用蒸馏，保持与已有 CNN/UNet/VAE/cVAE 及 `pilot_*` checkpoint 的向后兼容。

### 2.4 真实 HDR 定量评测模块 (`hdr_nvs/metrics.py`, `render.py`)

在 `render.py` 中新增 `--gt-hdr-dir` 参数，读取留出视角对应的真实 `.exr`（线性 HDR Ground Truth）：

1. **曝光基准对齐**：由于单曝光 LDR 无法决定全局绝对亮度常数，评测前在未饱和区域用中位数比率将预测 $I_{\text{hdr}}$ 对齐到 GT EXR 的曝光尺度。
2. **核心评测指标**（写入 `test_renders/metrics.json`）：
   * **$\mu$-law Tonemapped PSNR / SSIM**（$\mu = 5000$，HDR-NVS 顶会通用主指标）：

$$
T_\mu(x) = \frac{\log(1 + \mu \cdot \text{clamp}(x / P_{99}, 0, 1))}{\log(1 + \mu)}
$$

   * **Log-Domain HDR-PSNR**：在 $\log(1 + x)$ 空间计算全图及**仅饱和区** PSNR，直接量化高光恢复准确度。
   * **Linear LDR PSNR / SSIM**：沿用现有指标，确保引入 HDR 先验后不破坏原始 LDR 视角一致性。

---

## 3. 7,000 步消融与对照实验设计

基于已验证的 7,000 步配置（`dog` 场景 `*_3.png`，`seed=0`，`256 px`，`5,000` $\to$ `50,000` 点，增密窗口 `[200, 4000)`，每 `100` 步增密，`threshold=0.90`，`sharpness=40.0`，`warmup=500`），顺序跑以下 **4 组对照实验**（不覆盖旧 `outputs/pilot_*` 目录）：

| 实验目录 | 解码器 | 伪监督模式 | 共识加权 | 验证目的 |
| :--- | :--- | :--- | :--- | :--- |
| `outputs/distill_A_cnn_7k` | 原版单步 CNN | `final_only` | 关闭 | 基线：单步 CNN + RecurrentHDR 最终输出 |
| `outputs/distill_C_final_only_7k` | ConvGRU ($K=3$) | `final_only` | 关闭 | 消融 1：验证“逐档位蒸馏”是否优于只监督最后一步 |
| `outputs/distill_C_stepwise_7k` | ConvGRU ($K=3$) | `stepwise` | 关闭 | 消融 2：验证逐档位蒸馏对高光层级与 HDR-PSNR 的提升 |
| `outputs/distill_C_full_7k` | ConvGRU ($K=3$) | `stepwise` | 开启 (`2000` 步) | **完整方法**：验证跨视角共识加权对闪烁与指标的增益 |

### 3.1 执行命令模板

```bash
cd /home/intern/HDR-NVS_Idea1
PY=/home/intern/miniconda3/envs/instanthdr/bin/python
DATA=/home/intern/HDR-GS/data_hdr/synthetic/dog
PRIOR_DIR=outputs/priors/dog_recurrenthdr_k3
GT_HDR_DIR=/home/intern/HDR-GS/data_hdr/synthetic/dog/exr

# 1. 完整方法：distill_C_full_7k
OMP_NUM_THREADS=2 "$PY" train.py \
  --source "$DATA" --output outputs/distill_C_full_7k \
  --image-glob '*_3.png' --seed 0 \
  --decoder-type recurrent_logev --recurrent-steps 3 --max-step-ev 2.0 \
  --soft-mask-threshold 0.90 --soft-mask-sharpness 40.0 --decoder-warmup-steps 500 \
  --prior-dir "$PRIOR_DIR" --prior-mode stepwise \
  --distill-weight 0.1 --step-weights 0.2,0.3,0.5 \
  --consensus-start-step 2000 --consensus-gamma 1.5 \
  --latent-dim 16 --decoder-hidden 32 --alpha 0.05 \
  --max-dimension 256 --initial-points 5000 --max-points 50000 \
  --iterations 7000 --densify-from 200 --densify-until 4000 \
  --densify-interval 100 --save-every 3500 --log-every 50

# 2. 留出视角渲染与真实 HDR (EXR) 评测
OMP_NUM_THREADS=2 "$PY" render.py \
  --checkpoint outputs/distill_C_full_7k/checkpoint_007000.pt \
  --gt-hdr-dir "$GT_HDR_DIR" \
  --output outputs/distill_C_full_7k/test_renders
```

*(其余三组按上表调整 `--decoder-type`、`--prior-mode`、`--consensus-start-step 0` 及 `--output` 目录即可。)*

---

## 4. 单元测试与阶段验收标准

### 4.1 必跑单元测试 (`tests/`)

使用 `OMP_NUM_THREADS=2 "$PY" -m unittest discover -s tests -v` 执行，新增以下 4 项验证：

1. **尺度对齐测试**：构造人工缩放 $3.5$ 倍的伪 HDR，验证对齐后未饱和区误差 $< 10^{-5}$。
2. **逐档位梯度测试**：验证 $\mathcal{L}_{\text{distill}}$ 能产生有限且非零的梯度回传到第 $1, 2, 3$ 步的 ConvGRU 和 `specular_latents`，且在 `step <= decoder_warmup_steps` 时严格为 $0$。
3. **共识加权测试**：验证偏差越大的像素 $W_{\text{cons}}$ 越小，且 $W_{\text{cons}}$ 不向 $I^{(t)}$ 反传梯度（`stop_gradient` 生效）。
4. **零泄漏测试**：验证留出视角即使在 `prior_dir` 中不存在，训练也能正常完成且不报错。

### 4.2 阶段验收标准（Go 条件）

* **LDR 不退化**：`distill_C_full_7k` 的留出线性 LDR PSNR 与无先验 `pilot_C_fix_7k`（$39.1739\text{ dB}$）相比退化不超过 $0.3\text{ dB}$。
* **HDR 显著提升**：相对无先验基线，留出视角的 **$\mu$-law PSNR** 和 **饱和区 Log-HDR PSNR** 显著提升，且 `distill_C_full_7k` 优于 `distill_A_cnn_7k` 与 `distill_C_final_only_7k`。
* **高光层级清晰**：导出的 `*_step{1,2,3}_ev.png` 热力图呈现清晰的逐档位高光递增，不再出现无先验时后两步趋于保守退化的现象。
* **数值与兼容稳健**：全过程零 `NaN/Inf`、零单调性违规，旧 checkpoint 渲染结果保持逐元素一致。