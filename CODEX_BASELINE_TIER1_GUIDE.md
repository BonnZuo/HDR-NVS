# Codex 实验指导：Tier 1 现有方法与多范式 Baseline 对比（400×400, 15k 步）

请在 `/home/intern/HDR-NVS_Idea1` 仓库中实现并运行 **Tier 1（`chair_exp4` & `bear_exp4`，400×400 分辨率，15,000 步）** 的五组对比实验，补齐 LPIPS、96 帧轨迹时序一致性与多档重曝光可视化。请严格保持对已有旧 checkpoint 与现有 54 项单元测试的向后兼容。

---

## 1. 严格命名规范（强制要求）

在所有**图表、图例、标题、多曝光拼图、轨迹视频字幕以及报告表格**中，**禁止使用 `B1 / B2 / B3 / B4` 等代号**，统一使用以下明确的方法名称：

1. `Vanilla 3DGS`（纯单曝光 LDR 基线）
2. `2D-to-3D (Offline)`（离线 2D 先验转 HDR 后直接训 3DGS）
3. `3D-to-2D (Post-Proc)`（纯 LDR 3DGS 渲染后再逐帧过 RecurrentHDR）
4. `Dual-SH (PriorGS-style)`（双组 SH 光栅化前对数提升，两阶段冻结）
5. `Ours (LREE +1 EV)`（SH3 + 16D Latent + 闭环 `+1 EV` 渐进蒸馏，两阶段冻结）

*(目录名可使用对应短 slug：`vanilla_3dgs`、`offline_2d_to_3d`、`postproc_3d_to_2d`、`dual_sh_gain`、`ours_lree_1ev`。)*

---

## 2. 缺失 Baseline 实现与接口对齐

### 2.1 `Vanilla 3DGS`
- 纯单曝光线性 LDR 监督训练原生 3DGS（3 阶 SH，无 `specular_latents`、无解码器、无蒸馏），训满 15,000 步。

### 2.2 `2D-to-3D (Offline)`
- 直接使用训练集 30 个视角的曝光对齐 RecurrentHDR 最终输出 $T_{\text{final}}$ 作为伪 HDR 监督，训练原生 3DGS（3 阶 SH，不对输出做 `[0, 1]` clamp，以支持 $>1$ 的 HDR 辐射度输出，建议在 $\log(1 + \text{HDR})$ 域计算 L1 + SSIM 损失以防高光梯度爆炸），训满 15,000 步。

### 2.3 `3D-to-2D (Post-Proc)`
- 直接复用同场景训练好的 `Vanilla 3DGS` 15k checkpoint，无需重新训练。
- 在评测留出视角与 96 帧连续轨迹时：先由 `Vanilla 3DGS` 渲染出线性 LDR 图像，再逐帧送入 RecurrentHDR 推理得到 HDR 图像（并按未饱和区 `[0.05, 0.85]` 中位数与输入 LDR 对齐）。
- **关键效率审计**：统计 `3D-to-2D (Post-Proc)` 的推理 FPS 与峰值显存时，**必须包含 `3DGS 光栅化 + RecurrentHDR 前向推理` 完整链路耗时**。

### 2.4 `Dual-SH (PriorGS-style)` (`--color-mode dual_sh_gain`)
- 在 `hdr_nvs/gaussian_model.py` 与 `hdr_nvs/renderer.py` 中新增双组 SH 管线：
  1. 在 Base SH3 之外，为每个高斯体新增零初始化的 Gain SH3（`gain_dc`: `[N, 1, 3]`，`gain_rest`: `[N, 15, 3]`），同步维护增密、裁剪与 checkpoint/PLY 往返。
  2. **光栅化前提升**：计算 `c_base = clamp(sh_eval(base), 0.0, None)` 与非负对数增益 `g = clamp(softplus(sh_eval(gain)) - softplus(0), 0.0, 6.0 * ln(2))`（Stage 1 期间强制 `g = 0`），得到 `c_hdr = c_base * exp(g)`，将 `[c_base, c_hdr]` 拼为 6 通道经单次 `gsplat` 光栅化输出 `I_base` 和 `I_hdr`。
  3. **两阶段冻结**：Stage 1（`1..13500`）纯 LDR 训基础 3DGS 与 Base SH3；Stage 2（`13501..15000`）冻结基础 3DGS 六类参数，仅优化 `gain_dc / gain_rest`，使用相同的逐通道截断掩码（0.985）、未截断通道去 clamp L1、未饱和区正则（$\alpha=0.05$）与最终教师蒸馏（$\beta=0.1$）。

### 2.5 `Ours (LREE +1 EV)`
- 沿用已验证的 `lree_1ev`（K=3, `ev1_progressive`, 2/4/8 封顶, channel 蒸馏 0.985, $\alpha=0.05, \beta=0.1$, 共识关闭），配合两阶段冻结（`1..13500` Stage 1 + `13501..15000` Stage 2）。

---

## 3. 单元测试 (`tests/`)

- 为 `dual_sh_gain`、`2D-to-3D (Offline)` 与 `3D-to-2D (Post-Proc)` 推理封装补充单元测试（覆盖前向 6 通道光栅化、Stage 2 基础参数冻结逐元素不变、checkpoint 往返及旧 checkpoint 兼容性）。
- 使用 `/home/intern/miniconda3/envs/instanthdr/bin/python` 和 `OMP_NUM_THREADS=2` 运行完整 `unittest`，确保全部通过。

---

## 4. Tier 1 对比实验执行 (`chair_exp4` & `bear_exp4`, 400×400, 15k 步)

- 不要覆盖任何已有 `outputs/*` 目录，新实验统一输出至 `outputs/baseline_compare_15k/<scene>/<method_slug>`。
- **数据与先验准备**：复用 `chair_exp4` 和 `bear_exp4` 的独立数据副本（30 训练 / 5 留出视角，**训练严禁读取 EXR**）。检查现有 RecurrentHDR 缓存分辨率：若为 256px，请在 `outputs/baseline_compare_15k/priors_400/` 下为两个场景的 30 个训练视角单独生成 400×400 的 RecurrentHDR 缓存（不改动旧缓存）。
- **统一训练配置**：分辨率 `400×400`，`seed=0`，初始最多 10,000 点，点数上限 200,000，增密窗口 `[500, 7000)`、间隔 100，总预算 **15,000 步**（两阶段方法设置 `--decoder-warmup-steps 13500 --freeze-base-after-step 13500`）。

### 4.1 统一评测指标
在 5 个留出视角上计算：
1. **LDR 保真度**：线性 LDR `PSNR ↑`、`SSIM ↑`、`LPIPS ↓`（若环境已装 `lpips` 则用 AlexNet，否则明确注明），以及近饱和区 `MSE ↓`。
2. **HDR 恢复精度**（与 GT EXR 按未饱和区 `[0.05, 0.85]` 中位数对齐）：`HDR μ-law PSNR ↑ / SSIM ↑ / LPIPS ↓`（$\mu=5000$，每视角 GT P99）、全图 `Log-HDR PSNR ↑`、饱和区 `Log-HDR PSNR ↑`。
3. **多视角时序一致性**：在每个场景最近的两个留出相机之间，按 Slerp 插值生成 **96 帧、400×400、24 FPS** 连续轨迹，计算相邻帧的 `HDR Depth-Warp L1 ↓`（在 $\log(1+\text{HDR})$ 域计算，统一有效像素掩码以便公平对比）与 `HDR 时序闪烁度 (Temporal Flicker) ↓`。
4. **系统效率**：RTX 4090 上 `400×400, batch=1` 的完整链路**推理 FPS ↑**、**推理峰值 CUDA 显存 (GiB) ↓**、**训练总耗时 (s) ↓** 与 **模型参数量 (M) ↓**。

### 4.2 定性可视化与报告产物（严格使用方法名称标注）
在仓库根目录生成 `BASELINE_COMPARE_15K_RESULTS.md`，所有图表与视频放于 `outputs/baseline_compare_15k_report/`：
1. **核心指标柱状对比图 (`metric_comparison.png`)**：对比 5 种方法在两场景上的 LDR PSNR、HDR μ-law PSNR、饱和区 Log-HDR PSNR、时序一致性与推理 FPS，**图例与坐标轴必须显示完整方法名称**。
2. **多档重曝光对比图 (`multi_ev_comparison_<scene>.png`)**：选取每场景过曝占比最大的留出视角，对 `GT EXR` 及 5 种方法统一施加 **`-2 EV`、`0 EV`、`+2 EV`** 曝光缩放并做统一 $\mu$-law / Reinhard 色调映射，附带高光区域局部放大框（Zoom-in Crops），**每列标题直接使用完整方法名称**。
3. **96 帧连续轨迹并排视频 (`trajectory_compare_<scene>.mp4`)**：将 `2D-to-3D (Offline)`、`3D-to-2D (Post-Proc)`、`Dual-SH (PriorGS-style)` 与 `Ours (LREE +1 EV)` 四路画面并排渲染（统一全局色调映射，不做逐帧归一化），**每路画面左上角叠加对应方法名称水印**。
4. **论文级 LaTeX 主表**：在报告末尾附带可直接编译的 `booktabs` LaTeX 汇总表代码（方法列使用完整方法名称，最优加粗、次优下划线）。