# SH 颜色表示消融实验结果

实验日期：2026-11-23。依据 [sh消融实验方案.md](sh消融实验方案.md) 执行，三组均完成 300 步 smoke test、10,000 步正式训练、6 个快照评估、30 个训练视角及 5 个留出视角渲染、96 帧同路径新视角渲染。原始方案未改动。

## 结论与架构选择

A 的最终留出 PSNR 最高，为 **40.009 dB**；B 的留出 SSIM 最高，为 **0.99007**。B 早期像素重建收敛更快，不能用本次结果声称全隐特征必然造成收敛缓慢。C 是效率候选：相对 A，峰值 allocated 显存降低 **26.7%**、推理 FPS 提升 **11.9%**、最终模型参数总量减少 **59.9%**，代价是留出 PSNR 降低 **0.838 dB**。

建议下一阶段继续用 **A 作为质量基准，C 作为效率候选**。B 保留为可行的纯隐特征对照，不能因原先的收敛预期而排除。现有结果不足以直接将主干替换为 C，也不足以声称 SH 不可或缺。

## 定量结果

| 指标 | A: SH3 + 16 | B: Latent32 | C: SH0 + 16 |
|---|---:|---:|---:|
| 留出 PSNR @500 (dB) | 15.239 | 16.203 | 15.562 |
| 留出 PSNR @2000 (dB) | 32.835 | 36.406 | 32.664 |
| 留出 PSNR @2500 (dB) | 33.724 | 37.539 | 33.566 |
| 留出 PSNR @10000 (dB) | 40.009 | 39.733 | 39.170 |
| 留出 SSIM @10000 | 0.98925 | 0.99007 | 0.98738 |
| 训练 PSNR @10000 (dB) | 42.929 | 44.026 | 40.933 |
| 训练−留出 PSNR (dB) | 2.920 | 4.293 | 1.762 |
| 最终高斯数 | 199,710 | 126,143 | 198,862 |
| 高斯参数总数 | 14,978,250 | 5,424,149 | 5,965,860 |
| 解码器参数总数 | 61,859 | 243,523 | 61,859 |
| 每高斯外观维数 | 64 | 32 | 19 |
| 峰值 allocated 显存 (GiB) | 0.746 | 0.784 | 0.547 |
| 训练速度 (ms/iter) | 11.883 | 14.254 | 10.807 |
| 推理 FPS | 302.2 | 246.7 | 338.1 |
| 留出未截断 HDR P99 | 0.9556 | 0.9517 | 0.9559 |
| 留出未截断 HDR Max | 1.7373 | 1.2548 | 1.2011 |
| 留出残差平均强度 | 0.002770 | 0.368470 | 0.000087 |
| 留出残差 / HDR 强度总和 | 0.007512 | 1.000000 | 0.000236 |
| 轨迹 depth-warp L1 | 0.001423 | 0.001726 | 0.001390 |
| 轨迹平均有效像素 | 159083 | 127822 | 159974 |

- PSNR/SSIM 对 `clamp(HDR,0,1)` 与线性 RGB 目标计算，逐视角求均值。HDR P99/Max 使用未截断线性预测，P99 对 5 个留出视角的全部 RGB 元素联合统计。
- `specular / HDR` 为全部留出像素、全部通道的强度总和之比；B 的 specular 字段按接口约定就是完整 HDR，不能与 A/C 当作同一种物理残差解释。
- 显存是 `torch.cuda.max_memory_allocated()` 的 GiB，不包含驱动上下文、桌面和缓存 reserved memory。训练耗时分别为 A 118.83s、B 142.54s、C 108.07s；ms/iter 包含训练循环、日志及数据加载，扣除 checkpoint 保存时间，训练前初始化及最终 PLY 导出不计入。
- 推理在 400×400、batch=1 下，20 帧预热、100 帧计时，CUDA 同步；包含射线构建、SH（适用时）、光栅化、CNN 与 clamp，GPU 上常驻相机，不含图像编码、磁盘和指标计算。速度是本机一次测量，不作为跨硬件保证。

![收敛曲线](outputs/sh_ablation_report/convergence.png)

## 对 H1 / H2 / H3 的判定

**H1：本次像素重建证据不支持“全隐特征更慢”的预期。** B 在 500 步领先 A 0.964 dB，2,500 步领先 3.815 dB；最终高斯仅 126,143 个，没有出现超过点数预算的异常增密。全隐特征从零 latent 初始化时，第 1 步的几何梯度确实为零；latent 更新后几何梯度正常，此点由真实 CUDA 测试验证。但 PSNR 是外观指标，没有几何真值，因此不能据此直接判定真实几何收敛更快或完全证伪几何层面的 H1。

**H2：有泛化差值增大的迹象，尚未证明严重闪烁。** B 的训练−留出 PSNR 差值为 4.293 dB，大于 A 的 2.920 dB；但 B 最终留出 PSNR 仅比 A 低 0.275 dB，SSIM 反而更高。轨迹 warp L1 在 B 上较高，不过其有效像素也较少，不能当作同一像素集合上的严格比较。该指标还包含合法视角相关反光、预期深度误差和遮挡误差，不能直接等同于闪烁。

**H3：部分支持效率收益，尚未支持质量与高光表达全面打平。** C 的显存和 FPS 最好，泛化差值最小，但 PSNR/SSIM 都低于 A。C 的残差强度总和仅占预测 HDR 的 0.0236%，说明本次单曝光重建主要依赖 DC 基础色；不能声称解码器已经充分接管所有视角相关高光。A 的残差也包含纹理和边缘修正，并非已验证的物理镜面分离。

## 定性抽查与可视化

已抽查全部 5 个留出视角并排图、同路径第 0/24/48/72/95 帧以及 base/specular 分量图。在这些 400×400 视图上，未见 B 相对 A/C 大范围新增浮空噪点或空洞；整体图像接近。关键帧不能排除细微逐帧闪烁，因此保留完整并排视频供连续播放核查。

- [留出视角并排图](outputs/sh_ablation_report/heldout_comparison.png)
- [base / specular 分量图](outputs/sh_ablation_report/components_comparison.png)
- [连续轨迹并排视频](outputs/sh_ablation_report/trajectory_comparison.mp4)
- [连续轨迹关键帧](outputs/sh_ablation_report/trajectory_keyframes.png)
- [完整 JSON 数据](outputs/sh_ablation_report/summary.json) / [CSV 表格](outputs/sh_ablation_report/summary.csv) / [矢量收敛曲线 PDF](outputs/sh_ablation_report/convergence.pdf)

## 实际控制变量和执行细节

- 场景 `/home/intern/HDR-GS/data_hdr/synthetic/dog`，固定 `*_3.png`；`eval_every=8`，30 训练 / 5 留出视角；sRGB 转线性、黑色背景。
- 所有组 `seed=42`，正式分辨率 400×400，初始 10,000 点、预算 200,000 点；增密从 500 步开始，间隔 100，7,000 步前结束；透明度按原默认在 3,000/6,000 步重置。
- A：3 阶 SH + latent16 + CNN32 + alpha0.05；B：无 SH + latent32 + CNN64 + alpha0；C：0 阶 SH + latent16 + CNN32 + alpha0.05。所有组均为联合训练，不启用 Phase 2 的伪 HDR、LPIPS 或跨视角监督。
- 保留原 SH 升阶策略：A 初始为 DC，每 1,000 步升一级，3,000 步达 3 阶。C 固定 DC，B 完全不创建 SH 参数。因此 500 步时 A/C 的有效 SH 阶数相同。
- 原方案正文要求 500/2,000/5,000/10,000 步，表格又要求 2,500 步。实际快照为 **500、2,000、2,500、5,000、7,500、10,000**，并逐一计算留出指标。
- 原有 `outputs/validation/novel_cameras.json` 只有一个 128×128 相机，不足以验证连续轨迹。实际在最近的两个留出相机 `0_3.png → 7_3.png` 之间，以 Slerp 插值旋转、线性插值位置/内参，生成 96 帧、400×400、24 FPS 轨迹，三组完全相同。共用相机文件为 [novel_cameras_sh_ablation.json](outputs/validation/novel_cameras_sh_ablation.json)。视频统一使用 `HDR/(1+HDR)` 后转 sRGB，不作逐帧归一化。
- [控制变量审计](outputs/sh_ablation_provenance/controls_audit.json) 已核对共享配置、图像划分和从原场景/seed 重建的初始点索引、xyz、scale、opacity 哈希，三组一致。CUDA 光栅化仍存在非确定性，固定 seed 不保证逐位相同。

## 代码与验证

统一接口：`train.py --color-mode {sh_residual,full_latent,sh0_residual} --decoder-hidden N`（兼容原 `--hidden-dim`），`--save-steps` 补充关键快照。full_latent 强制 alpha=0，CNN 初始输出约 0.25；残差模式初始约 0.01。full_latent 不创建 SH，也不将其注册到优化器或拓扑同步；C 的最大 SH 阶数锁定为 0。

模式、解码器宽度和初始化写入 config/checkpoint；render 自动识别，resume 在未显式传入架构参数时从 checkpoint 恢复模式和宽度。`render.py --components` 导出 base/specular 数组及预览。旧 checkpoint 使用默认 sh_residual 路径。

验证记录：

- [17 项回归测试](outputs/sh_ablation_provenance/tests_final.log)，包含 CUDA 光栅化/几何梯度、增密裁剪、Adam 状态、三种模式的 PLY 与 checkpoint 往返。
- [全隐特征自动识别架构续训](outputs/sh_ablation_provenance/resume_auto_B.log)：不传颜色模式、latent 维度和 decoder 宽度，从 B 的 300 步快照恢复并训练到 301 步，同时验证 alpha 强制归零。
- [旧 checkpoint 渲染兼容](outputs/sh_ablation_provenance/legacy_render.log)。
- 三组 smoke 结果分别位于 `outputs/sh_smoke_A/metrics.json`、`outputs/sh_smoke_B/metrics.json`、`outputs/sh_smoke_C/metrics.json`。

复现入口（已完成的最终快照会复用；每组实际命令另存 `command.json`）：

```bash
cd /home/intern/HDR-NVS_Idea1
PY=/home/intern/miniconda3/envs/instanthdr/bin/python
OMP_NUM_THREADS=2 "$PY" scripts/run_sh_ablations.py
OMP_NUM_THREADS=2 "$PY" scripts/audit_sh_controls.py
OMP_NUM_THREADS=2 "$PY" scripts/summarize_sh_ablations.py
OMP_NUM_THREADS=2 "$PY" scripts/compare_sh_trajectories.py
```

训练、评测命令与环境见 [provenance](outputs/sh_ablation_provenance/)；训练产物分别在 [A](outputs/ablation_expA_sh3/)、[B](outputs/ablation_expB_full_latent/)、[C](outputs/ablation_expC_sh0/)。每组包含 6 个完整训练 checkpoint、PLY、逐步日志、config、各快照指标、30/5 视角原始 HDR 与分量数组、新视角 HDR 数组/PNG 和视频。

## 结论适用范围

这是单场景、单 seed 的方案内架构比较；B 同时改变 latent 维度、CNN 宽度和正则权重，因此差异不能单独归因于 SH 是否存在。留出图像不参与监督，但共享原场景的 SfM 点云及相机，不是完全隔离的几何重建测试。

本实验只用单曝光 LDR 截断监督，没有使用独立 HDR 真值。预测超过 1 或残差分量存在，不代表真实辐射值、高光强度或物理分解已经恢复。若下一阶段要判断 HDR 高光能力，应在一致的 HDR 先验/真值条件下继续比较；现阶段优先保留 A 质量基准和 C 效率候选。
