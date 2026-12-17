# ConvGRU + Log-EV 小规模验证结果

执行日期：2026-11-24（Asia/Shanghai）。依据 [convgru_log_ev.md](convgru_log_ev.md) 完成实现、21 项测试、300 步烟雾测试、A/B/C 各 3,000 步训练及全部 5 个留出视角导出。

**结论：本轮 No-Go。** 循环解码器的数值稳定性、梯度回传、未饱和区平均曝光增量和显存开销通过验证；C 的留出 PSNR 比 A 低 **0.512 dB**，超过方案允许的 0.3 dB 退化。SSIM 同时小幅下降。因此未满足全部进入逐档位蒸馏阶段的条件。本结果只针对该场景、该种子和该训练预算，不能推断 HDR 绝对强度准确性。

## 设置与实现

- 硬件：RTX 4090 24 GB；PyTorch 2.2.0+cu121；gsplat 1.4.0+pt22cu121；`OMP_NUM_THREADS=2`。完整环境见 [environment.json](outputs/recurrent_logev_report/environment.json)。未安装或更换环境包。
- 数据：`/home/intern/HDR-GS/data_hdr/synthetic/dog`，只使用 `*_3.png`；30 训练 / 5 留出视角；沿用 sRGB 转线性、黑背景、按文件名每 8 张留出的现有配置。
- 三组均为 seed=0，256 px、5,000 初始点、50,000 点上限、latent=16、hidden=32、alpha=0.05；200–2,000 步间每 100 步增密；在 1,500 / 3,000 步保存。未使用伪 HDR、蒸馏或额外监督。
- A：原 CNN 加法残差；B：ConvGRU 更新一次，最大 +6 EV；C：共享 ConvGRU 更新三次，每次最大 +2 EV。B 仍包含一次 ConvGRU 更新，表示不做多步展开。
- 新增 `ConvGRUCell`、`RecurrentLogEVDecoder`、渲染分支、逐步掩码曝光正则、CLI 别名 `--decoder-type` 与三个循环参数、配置恢复校验和逐步图像导出。保留原有 CNN/UNet/VAE/cVAE 行为。
- `delta_ev_steps` 按方案实际存储自然对数增量 **Δe**；转换到 EV 档数须除以 ln(2)。软阈值 0.85 直接作用于线性辐射值；监督中的未饱和阈值为 sRGB 0.95 转线性后的约 0.890005。
- 每次迭代检查总损失、最终 HDR、各步 Δe、所有已有梯度，以及优化/拓扑更新后的全部参数是否有限；发现异常立即中止。没有用梯度裁剪或数值替换掩盖异常。

## 三组定量结果

PSNR/SSIM 在**线性 LDR**空间计算，先逐视角统计，再取 5 个视角算术均值。

| 指标 | A：CNN | B：K=1 Log-EV | C：K=3 Log-EV |
| --- | ---: | ---: | ---: |
| 留出 PSNR / dB | 37.5193 | 37.3386 | 37.0076 |
| 留出 SSIM | 0.986121 | 0.984946 | 0.984449 |
| 未饱和区平均 Δe | N/A | 0.000261 | 0.000659 |
| 任意留出视角、任意步的最大未饱和区平均 Δe | N/A | 0.000329 | 0.001680 |
| 训练数值异常次数 | 0 | 0 | 0 |
| 峰值已分配 CUDA 显存 / GiB | 0.2505 | 0.2208 | 0.3470 |
| 训练时间 / ms/iter | 6.120 | 5.977 | 8.181 |
| 3,000 步训练时间 / s | 18.361 | 17.930 | 24.543 |
| 最终高斯数量 | 49,916 | 49,891 | 49,898 |
| 第 1 步训练总损失 | 0.342719 | 0.358479 | 0.352546 |
| 第 3,000 步训练总损失 | 0.006618 | 0.006988 | 0.007087 |

显存是 `torch.cuda.max_memory_allocated()`，不包含桌面、CUDA 上下文及缓存保留空间。时间为训练循环墙钟时间减去 checkpoint 保存时间，再除以 3,000；包含首次 CUDA 算子准备、记录与逐步数值检查，排除数据读取、模型创建、最终 PLY 保存和渲染。不是纯网络推理延迟。A/B/C 顺序运行，未并发争抢 GPU。

C 相对 A 耗时增加 **33.67%**，峰值已分配显存增加 **0.0965 GiB**（约 0.104 GB）；处于方案预计的 15%–35% 时间增量范围及 <2 GB 显存增量要求内。

![训练与性能对比](outputs/recurrent_logev_report/comparison.png)

## 逐步曝光与梯度诊断

未饱和区均值采用对应区域内的 RGB 元素作分母，按区域元素数聚合全部留出视角，再平均循环步，避免整图均值稀释暗部指标。每个视角每一步均低于 0.02；这些均值不表示每个未饱和像素的增量都接近零。

| C 组观测量 | 第 1 步 | 第 2 步 | 第 3 步 |
| --- | ---: | ---: | ---: |
| 未饱和区域平均原始 Δe | 0.001039 | 0.000718 | 0.000221 |
| 饱和区域平均原始 Δe | 0.012648 | 0.017956 | 0.007024 |
| 未饱和区域平均有效 EV（Δe × mask / ln2） | 0.000374 | 0.000330 | 0.000106 |
| 饱和区域平均有效 EV | 0.011048 | 0.016623 | 0.006923 |

C 在所有留出视角的逐像素单调性违规次数为 **0**；B 也为 0。C 的跨视角 HDR 最大值序列为 **1.0909 → 1.1184 → 1.6221 → 2.4497**。这是各阶段分别取最大值，未必对应相同视角或像素；同一视角 `0_3.png` 的序列为 **1.0847 → 1.0852 → 1.5848 → 2.4497**。没有违反每步最多 ×4 的边界，但后两步比第一步更显著，不能只凭单调性便认定平滑、合理的曝光层级已学到。

已检查 `0_3.png`、`17_3.png` 的逐步图和热力图。饱和区域的平均有效增量明显高于未饱和区域；增强显示后仍能看到桌面、地毯和物体边缘的局部响应。增量并非只落在最亮核心，也没有足够证据认定已形成预期的逐档位高光层级。因此高光层级指标记为**部分支持，尚未充分通过**。

![逐步图与固定 0–2 EV 热力图](outputs/recurrent_logev_report/progression_0_3.png)

![固定 0–0.05 EV 增强显示；超出显示范围截断](outputs/recurrent_logev_report/ev_detail_0_3.png)

仅对 C 最终 checkpoint 在 `17_3.png` 的最终输出计算 `mean(log1p(I_K))`，不添加中间损失，分别展开 K=1/2/3。K=3 时 base、光栅化 latent、全部有梯度的高斯参数及解码器参数的梯度均有限且非零。K=3 对 K=1 的梯度范数比值：base **0.9976**、xyz **1.0010**、高斯 specular_latents **2.0366**。在该诊断中没有观察到明显的梯度衰减；这不等同于对任意训练状态的无衰减保证。完整数据见 [final_step_gradients.json](outputs/recurrent_logev_report/final_step_gradients.json)。训练采样点的梯度范数范围见 [summary.json](outputs/recurrent_logev_report/summary.json)。

## 测试与判定

全部 **21/21** 项测试通过，包含真实 CUDA 光栅化测试，无跳过。新增测试覆盖单调性/曝光上界、最高达 1e30 的有限输入、最终 K=3 输出到各模块与高斯几何的梯度、逐步掩码正则、完整 checkpoint 恢复后逐元素一致，以及配置不匹配拒绝加载。极大输入测试保留 FP32 表示范围；不声称任意接近 FP32 极限的输入乘以曝光增益仍不会溢出。

300 步 128 px 烟雾测试完成，损失 **0.353624 → 0.037785**，训练循环耗时 **2.394 s**，峰值已分配显存 **0.1574 GiB**，最终 5,994 个高斯，无数值异常。

| Go 条件 | 结果 |
| --- | --- |
| 全程零 NaN/Inf，梯度可回传 | 通过 |
| 未饱和区域平均 Δe < 0.02 | 通过，包括每视角每步 |
| 高光合理地逐级激活 | 部分支持，局部边缘响应仍存在 |
| C 相对 A 的 PSNR 退化不超过 0.3 dB，SSIM 基本持平 | **未通过：−0.5117 dB；SSIM −0.001671** |
| 显存增量 <2 GB | 通过 |

**后续建议**：先定位 LDR 退化和高光边缘响应。单曝光 clamp 监督对超过 1 的辐射值不提供唯一约束，当前结果不能确定退化的具体成因。应在独立后续实验中检查循环正则权重、软阈值策略与更长收敛预算，再重新执行相同对照；本轮未追加调参、未接入 2D HDR 先验，保留原方案的结论边界。

## 产物与复现

- [全部运行命令](outputs/recurrent_logev_report/commands.sh)、[测试日志](outputs/recurrent_logev_report/unit_tests.log)、[数值汇总](outputs/recurrent_logev_report/summary.json)。
- [运行与输入 SHA256 清单](outputs/recurrent_logev_report/manifest.json)、[实验源码快照](outputs/recurrent_logev_report/source_snapshot.tar.gz)。
- A/B/C 的 `config.json`、`train_metrics.jsonl`、1,500/3,000 步 checkpoint、PLY 和 5 视角 `test_renders` 位于 `outputs/pilot_A_cnn`、`outputs/pilot_B_rec1_logev`、`outputs/pilot_C_rec3_logev`。
- 循环组逐视角导出 `*_step{t}_tonemapped.png`、固定范围 `*_step{t}_ev.png`、未经显示缩放的 `*_step{t}_delta_log.npy` 和 `*_step{t}_mask.npy`。每视角定量指标均写入各自的 `test_renders/metrics.json`。
- [批量执行脚本](scripts/run_recurrent_pilots.py)拒绝覆盖已有实验目录。重跑前应保留/迁移已有目录，或根据命令文件使用新的输出路径。

```bash
cd /home/intern/HDR-NVS_Idea1
PY=/home/intern/miniconda3/envs/instanthdr/bin/python
OMP_NUM_THREADS=2 "$PY" scripts/summarize_recurrent_pilots.py
OMP_NUM_THREADS=2 "$PY" scripts/diagnose_recurrent.py \
  --checkpoint outputs/pilot_C_rec3_logev/checkpoint_003000.pt \
  --output outputs/recurrent_logev_report/final_step_gradients.json
```

这是单场景、单种子试验，没有多种子方差估计；PSNR 差值用于本轮预先设定的工程验收，不用于统计显著性结论，也不证明真实 HDR 恢复能力。
