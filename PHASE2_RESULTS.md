# Phase 2 实验记录

日期：2026-11-18。方案：[hdr_nvs_改进.md](hdr_nvs_改进.md)。

## 结论与边界

已完成 800×800、30,000 步的两阶段训练，接入 RecurrentHDR 伪监督、LPIPS、可见性筛选的跨视角约束，并在配对 EXR 上计算 HDR μ-PSNR 和 HDR-VDP-3。实现了 CNN、VAE、条件 VAE 和 U-Net，以及 latent 0/16/32 消融。

该场景的 LDR 重建质量较高，伪 HDR 先验在短程配对消融中改善了饱和区 HDR 指标；但真实 EXR 中的高光强度仍被明显低估。当前证据不能说明模型已准确恢复真实 HDR，也不能支持顶会水平或相对于所有基线的优势。场景只有一个，只有部分短程配置做了两个随机种子。

此前方案中“LDR PSNR 提高证明几何正确”的表述过强：LDR 重建指标只能间接反映图像重建，不能单独证明几何准确。

## 数据与训练

数据是本机 HDR-GS 提供的 `data_hdr/synthetic/dog`：COLMAP 注册的固定曝光 `*_3.png`，30 个训练视角和 5 个按文件名每 8 张留出的测试视角。输入 PNG 为 800×800，对应 EXR 用于**评估**；生成伪标签和训练未读取 EXR。初始化使用所有 10,919 个 COLMAP SfM 点；SfM 点云本身来自现有重建，所以留出的是图像监督，不是独立重建的几何。

- [RecurrentHDR](https://github.com/compphoto/RecurrentHDR) 对 30 张训练图独立推理；推理尺寸 512、最多 4 个递归阶段，实际每张执行 2 阶段，输出恢复至 800×800，输入为线性 RGB。留出图像没有生成伪标签。权重 SHA-256：`435f4443fa89968d217e3e0b076b902c1976ca5707744c5a422e87dad10e6d85`。逐图信息：[manifest.json](outputs/phase2/pseudo/manifest.json)。
- 1–5,000 步：不执行解码器输出，latent 梯度清空、优化器不更新，SH 限制到 1 阶；5,001–30,000 步：联合优化，加入伪 HDR 残差 L1（log1p，权重 0.1）、饱和区 LPIPS（AlexNet，权重 0.01，每 10 步）与跨视角基础色约束（权重 0.05，每 20 步）。
- 跨视角项只选择 A 饱和、B 未饱和、两边通过 alpha/期望深度检查的高斯投影，要求 A 视角的基础色接近 B 的真实颜色。这是**基础色近似视角不变**的先验；没有强制镜面反射在两个视角相同。可见性筛选是近似的，不是精确表面对应。
- 增密 500–15,000 步，每 100 步执行，点数上限 100 万；最终 273,453 个。latent 学习率在解冻时从 0.01 开始衰减。峰值 `torch.cuda.max_memory_allocated` 约 2.13 GiB，不包含其他 GPU 进程或所有驱动/外部库占用。
- 第 1,000 步与第 5,000 步 checkpoint 的 decoder 参数逐元素相同，5,000 步 latent 全零；第 6,000 步 latent Adam 步数为 1,000。前半程首次运行发现零梯度可能推进 Adam 计数，已修复：从第 5,000 步恢复时清空该零状态，再从第 5,001 步开始计数。详见 [训练日志](outputs/phase2/full_800/train_metrics.jsonl)。

输出：[30,000 步 checkpoint](outputs/phase2/full_800/checkpoint_030000.pt)、[配置](outputs/phase2/full_800/config.json)、[PLY](outputs/phase2/full_800/point_cloud.ply)、[训练曲线](outputs/phase2/figures/full_training.png)。日志每 100 步采样一次：解冻且增密期间 latent 梯度范数中位数约 `9.36e-4`，增密结束后约 `6.83e-4`；由于学习率、视角和训练进度同时变化，不能从这两个数归因于拓扑更新，也不能证明没有视觉伪影。

## HDR 评估协议

1. 对每个测试视角，用 EXR 中的同名 HDR 图像作为参考，预测的 HDR 不截断。使用全部训练视角中的未饱和像素，计算线性 LDR / EXR 的**一个全局中位数比例**；该比例只用于评估坐标尺度，不用于训练。800×800 时为 2.93895；256×256 时为 2.81642。因为真实响应曲线未知，这只是近似标定，不是绝对辐射标定。
2. HDR μ-PSNR：固定 μ=5000，峰值为 512，映射 `log1p(μ*x/512)/log1p(μ)`，不裁剪映射值，再以数据范围 1 计算 PSNR。除全图指标外还报告输入 LDR 任一通道超过 0.95 的饱和像素指标。另报告 EXR 乘名义曝光 8 的结果；该数字来自 HDR-GS 的合成数据曝光设置，不代表已验证的相机响应。
3. 使用[官方 HDR-VDP-3 3.0.7](https://sourceforge.net/projects/hdrvdp/files/hdrvdp/3.0.7/)，`quality` 任务，60 pixels/degree；所有结果先按 800×800 渲染，再将线性 HDR 面积降采样至 256，使用相同的假设显示模型：线性值 1 对应 100 cd/m²、最高 1000 cd/m²、黑位 0.01 cd/m²，输出 Q_JOD。数据没有光度标定，**这些分数依赖假设显示条件**，不能当作绝对视觉测量。Octave 工具包在本项目 `.envs/hdrvdp` 内，与现有环境隔离。

上述比例使用训练视角的 HDR 参考，因此这是**评估阶段借助训练视角 HDR 校准**的结果；若实验要求训练和校准都完全不使用 HDR 真值，则应报告固定的名义曝光或独立标定值。对应两种 HDR μ-PSNR 均已保存。

## 800×800 主实验及 GaSLight 对照

5 个相同留出视角的算术平均，HDR μ-PSNR 使用上述训练视角全局尺度：

| 方法 | 训练步数 | LDR PSNR ↑ | LDR SSIM ↑ | 全图 HDR μ-PSNR ↑ | 饱和区 HDR μ-PSNR ↑ | HDR-VDP-3 Q_JOD ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 本方法，基础阶段 | 1,000 | 26.57 | 0.890 | 19.88 | 11.51 | 5.91 |
| 本方法，两阶段 | 30,000 | **33.13** | **0.977** | **20.69** | **12.58** | **6.46** |
| GaSLight 适配版 | 1,000 | 20.26 | 0.694 | 19.22 | 11.21 | 6.08 |

HDR-VDP 列以 800 渲染后降采样到 256 评估；其余列为 800 分辨率。名义曝光 8 时，本方法 30k 的全图 HDR μ-PSNR 为 15.56 dB，GaSLight 为 14.69 dB。原始结果：[本方法 30k](outputs/phase2/full_800/hdr_metrics_800.json)、[本方法 1k](outputs/phase2/full_800/hdr_metrics_1000.json)、[GaSLight](outputs/phase2/gaslight_result/hdr_metrics_800.json)、[HDR-VDP](outputs/phase2/full_800/hdrvdp3_from800/metrics.json)。

GaSLight 对照使用[官方公开权重及代码](https://github.com/lvsn/gaslight)：单帧 HDR 扩展训练图、再运行 1,000 步 HDR 3DGS；为适配该针孔 COLMAP 场景，使用与本方法相同的已知 COLMAP 相机和 SfM 点，固定相机位姿，并以线性 LDR 点云颜色初始化。它没有运行原始 VGGT 位姿/点云预测，因此是 **GaSLight 适配版，不是完整原版流水线**。测试视角由 GaSLight 自己的光栅化器渲染；相关产物：[初始化场景清单](outputs/phase2/gaslight_scene/manifest.json)、[优化记录](outputs/phase2/gaslight_result/HDR/optimization_summary.json)、[原生渲染](outputs/phase2/gaslight_result/native_800/)。

30k 和 1k 的预算不同；两者数值不能用来宣称计算效率或公平的等预算胜负。GaSLight 的 1,000 步高斯优化记录约 52 秒，**不包含**其单帧扩展；本方法约 54 秒第一阶段加约 1,077 秒恢复后训练，**不包含** RecurrentHDR 推理，且多个任务与其他 GPU 进程并行。时间仅供本次运行参考，不能据此下效率结论。

[留出 LDR 与 HDR 对比图](outputs/phase2/figures/heldout_hdr_comparison.png) · [等 1k 和 30k 图像对比](outputs/phase2/figures/baseline_comparison.png)

## 短程消融

短程配置：256×256、1,000 步、5,000 初始点、上限 16,000；两阶段配置前 200 步冻结；其他超参数尽量相同。完整模型结构消融各一个种子：[逐项结果](outputs/phase2/ablations/complete_summary.json)、[图](outputs/phase2/figures/ablation_results.png)。下表 Q_JOD 按 256 原生渲染评估；这些短训数字不能与上表 800 渲染后降采样直接比较。

| 模型 | LDR PSNR | 饱和区 HDR μ-PSNR | HDR-VDP-3 Q_JOD | 峰值 PyTorch 分配 GiB |
| --- | ---: | ---: | ---: | ---: |
| CNN latent 0，仅 2D 后处理 | 27.74 | 12.81 | 6.43 | 0.302 |
| CNN latent 16 | 28.73 | 12.68 | 6.33 | 0.322 |
| CNN latent 32 | 28.95 | 12.69 | 6.34 | 0.335 |
| 普通 VAE latent 16 | 13.01 | 8.40 | 4.72 | 0.371 |
| U-Net latent 16 | 28.52 | 12.56 | 6.26 | 0.351 |
| 改进条件 VAE latent 16 | 28.20 | 12.76 | 6.37 | 0.521 |

原 VAE 同时具有编码器、重参数化和 KL；训练时后验使用伪 HDR，测试时使用标准正态先验的零值。在 10 个训练视角，后验 LDR PSNR 29.42 dB，推理先验仅 13.00 dB，显示明显的训练/推理差距。新增条件 VAE 从输入特征和射线预测条件先验，并额外监督该先验的可部署输出；相同诊断分别为 28.78 与 28.74 dB，测试视角 PSNR 为 28.20 dB。后验诊断使用同图伪 HDR，只用于定位问题，不是可部署测试结果：[普通 VAE](outputs/phase2/ablations/vae16_two_stage/vae_diagnostic.json)、[条件 VAE](outputs/phase2/ablations/cvae16_two_stage/vae_diagnostic.json)。

由于初版消融的 LPIPS 模型构造会消耗训练随机数，原表中的有/无先验结果不构成严格配对。已隔离 LPIPS 初始化随机数和跨视角采样随机数，并用 seed 0、1 重跑四项关键对照，表内是两个种子的均值，均在 256 原生分辨率：

| 配置 | LDR PSNR | 饱和区 HDR μ-PSNR | HDR-VDP-3 Q_JOD |
| --- | ---: | ---: | ---: |
| 两阶段 + 伪 HDR + LPIPS + 跨视角 | 28.92 | 12.60 | 6.29 |
| 从零联合训练，其余相同 | 28.60 | 12.65 | 6.32 |
| 两阶段 + 伪 HDR + LPIPS，无跨视角 | 28.67 | 12.69 | 6.33 |
| 两阶段，无伪 HDR、LPIPS、跨视角 | 31.18 | 11.70 | 5.90 |

同为无跨视角的两组比较显示，伪 HDR 与 LPIPS **联合启用**使饱和区指标上升约 0.99 dB、LDR PSNR 下降约 2.51 dB；尚未将伪 HDR 和 LPIPS 单独消融，因此不能把收益归因于其中某一项。跨视角项在这两个种子上没有显示稳定 HDR 改善；两阶段与从零联合训练的差异也不足以支持普遍结论。配对初始化的 LPIPS 随机数隔离经[检查](outputs/phase2/rng_check/lpips_rng.json)；CUDA 算子并行仍有浮点差异。数据：[seed 0](outputs/phase2/paired_seed0/summary_hdrvdp.json)、[seed 1](outputs/phase2/paired_seed1/summary_hdrvdp.json)。

## 主要问题

- 对于 `0_3.png` 饱和像素，在上述训练视角尺度标定下，参考 HDR 的中位数为 **9.35**、第 99 百分位为 **19.60**；本方法分别为 **1.23** 和 **2.38**。这说明当前伪 HDR 约束没有恢复真实高亮尾部；数值取决于评估标定，但低估幅度很大。[统计](outputs/phase2/full_800/highlight_statistics.json)
- 800 模型直接以 256 分辨率重新光栅化并解码时，LDR PSNR 从 800 原生的 33.13 dB 降至 20.74 dB；先 800 渲染再降采样的 256 指标为 31.24 dB。两者还受图像缩放与采样方式影响，不能只归因于 decoder，但表明当前管线不具备可靠的跨分辨率渲染能力。不要把 256 直接渲染结果当成与 800 原生渲染可互换。
- [800 原生轨迹视频](outputs/phase2/full_800/trajectory_800/trajectory.mp4) 和[重投影统计](outputs/phase2/full_800/trajectory_800/temporal_metrics.json)已生成，48 帧的可见区域相邻帧线性 LDR warp-L1 为 0.00226；该指标包含遮挡、几何误差和真实视角相关变化，没有视频真值及其他方法的同轨迹对照，**不能证明无闪烁**。
- [PriorGS 论文](https://arxiv.org/abs/2610.41011)已提出使用单曝光 2D 伪 HDR 先验和 3DGS 重建，并引入 base–gain 表示与 CRF 约束；本实验仅实现不同的 latent/2D 解码和跨视角近似约束，不能把“伪 HDR + 3DGS”本身作为新颖性。尚未获得 PriorGS 的可运行同协议复现结果。
- [PanoHDR-NeRF](https://github.com/darthgera123/PanoHDR-NeRF)面向全景/全向输入；本次 dog 是针孔视角，尚未在兼容的全景数据上运行该基线。没有进行跨场景、真实相机、曝光重新渲染、独立 HDR 标定或统计显著性实验。

## 复现入口

```bash
cd /home/intern/HDR-NVS_Idea1
PY=/home/intern/miniconda3/envs/instanthdr/bin/python
OMP_NUM_THREADS=2 "$PY" -m unittest discover -s tests -v

# 伪标签：使用本机已有的 RecurrentHDR 环境和权重，只生成训练视角
OMP_NUM_THREADS=2 /home/intern/RecurrentHDR/.venv/bin/python scripts/generate_pseudo_hdr.py \
  --source /home/intern/HDR-GS/data_hdr/synthetic/dog --output outputs/phase2/pseudo \
  --image-glob '*_3.png' --max-dimension 800 --inference-size 512 --steps 4

# 全量训练。两个 legacy 开关重现本报告 30k 运行时的随机数调用顺序。
OMP_NUM_THREADS=2 "$PY" train.py \
  --source /home/intern/HDR-GS/data_hdr/synthetic/dog --output outputs/phase2/full_800_new \
  --image-glob '*_3.png' --max-dimension 800 --initial-points 11000 --max-points 1000000 \
  --iterations 30000 --stage1-steps 5000 --pseudo-dir outputs/phase2/pseudo \
  --pseudo-weight .1 --lpips-weight .01 --cross-view-weight .05 \
  --densify-from 500 --densify-until 15000 --densify-interval 100 \
  --save-every 1000 --log-every 100 --legacy-lpips-rng --legacy-cross-rng

OMP_NUM_THREADS=2 "$PY" scripts/evaluate_hdr.py \
  --checkpoint outputs/phase2/full_800/checkpoint_030000.pt --output outputs/phase2/full_800/hdr_metrics_800.json

# 先使用 render.py 输出 800px HDR，再按图像 stem 组织为 native_800/*.npy；当前目录已有链接。
OMP_NUM_THREADS=2 "$PY" scripts/evaluate_hdrvdp3.py \
  --checkpoint outputs/phase2/full_800/checkpoint_030000.pt \
  --pred-dir outputs/phase2/full_800/native_800 --resize-predictions \
  --output outputs/phase2/full_800/hdrvdp3_from800 --size 256

OMP_NUM_THREADS=2 "$PY" scripts/run_phase2_ablations.py --seed 0 \
  --output outputs/phase2/paired_seed0_new \
  --only cnn16_two_stage cnn16_no_prior cnn16_no_cross cnn16_joint
```

HDR-VDP 使用 `.envs/hdrvdp` 中安装的 Octave 10.3.0、image 2.20.1、statistics 1.6.7 和官方工具包；工具包 ZIP SHA-256：`baa5c25cca2e38176345a2a5423793459fbf571282396640c5e4ac85bf8381b3`。完整单元/CUDA 测试：[unittest.log](outputs/phase2/unittest.log)，15 项通过。原模型完整训练与消融使用已有的 PyTorch 2.2.0+cu121 / gsplat 1.4.0 环境；GaSLight 使用其独立环境。
