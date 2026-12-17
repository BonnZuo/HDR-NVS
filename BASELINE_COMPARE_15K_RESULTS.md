# Tier 1：400×400、15k 步对比结果

两场景各 30 个训练视角、5 个留出视角；seed=0。训练未读取 EXR。LPIPS 使用 AlexNet；HDR 与 GT 在未饱和区对齐。后处理 FPS 包含光栅化、RecurrentHDR 三步前向与曝光对齐。

轨迹采用距离最近的两个留出相机、96 帧和 24 FPS。所有方法共用 Vanilla 3DGS 的深度重投影有效掩码；Temporal Flicker 定义为相邻帧对齐后 log-HDR 有符号残差的空间均值绝对值（逐通道平均），并非真实视频闪烁标注。

参数量统计有效推理参数；后处理方法包含 RecurrentHDR，训练时间复用 Vanilla 3DGS。训练总耗时按训练日志创建至最终 PLY 文件最后写入的墙钟时间估算，包含进程启动和检查点/PLY 写入；部分训练期间运行了测试与短程验证，可能受 GPU 争用影响。HDR 饱和区沿用现有评测的像素任一通道阈值（输入 sRGB 0.95 转为线性值）。原生基线为兼容现有检查点格式保留了未使用的解码器容器；训练和推理都不调用该解码器，参数量与推理显存不包含它。

## chair_exp4

| 方法 | LDR PSNR | LDR SSIM | LDR LPIPS | Near-sat MSE | HDR μ PSNR | HDR μ SSIM | HDR μ LPIPS | Log-HDR PSNR | Sat Log-HDR PSNR | Depth-Warp L1 | Temporal Flicker | FPS | Memory GiB | Train s | Params M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla 3DGS | 32.5797 | 0.9447 | 0.0416 | 0.00020630 | 17.1456 | 0.7951 | 0.2740 | 21.8380 | 16.4125 | 0.00365909 | 0.00002714 | 730.0727 | 0.1553 | 84.7491 | 11.7959 |
| 2D-to-3D (Offline) | 27.2527 | 0.9222 | 0.0677 | 0.00023594 | 18.3416 | 0.8238 | 0.2161 | 22.2405 | 16.8180 | 0.00443792 | 0.00002537 | 725.4667 | 0.1521 | 119.4070 | 11.4915 |
| 3D-to-2D (Post-Proc) | 27.5712 | 0.9231 | 0.0672 | 0.00023185 | 18.2903 | 0.8220 | 0.2212 | 22.2338 | 16.8118 | 0.00558569 | 0.00053603 | 25.7050 | 1.0192 | 84.7491 | 117.7287 |
| Dual-SH (PriorGS-style) | 32.2047 | 0.9404 | 0.0436 | 0.00024700 | 17.5336 | 0.8018 | 0.2638 | 22.0282 | 16.6061 | 0.00387267 | 0.00002654 | 527.6113 | 0.1908 | 135.3734 | 21.3908 |
| Ours (LREE +1 EV) | 31.4494 | 0.9387 | 0.0492 | 0.00029524 | 17.5598 | 0.8025 | 0.2587 | 22.0794 | 16.6582 | 0.00461545 | 0.00003298 | 207.9641 | 0.2319 | 133.4364 | 15.0226 |

![多档重曝光](outputs/baseline_compare_15k_report/multi_ev_comparison_chair_exp4.png)
[96 帧轨迹](outputs/baseline_compare_15k_report/trajectory_compare_chair_exp4.mp4)

## bear_exp4

| 方法 | LDR PSNR | LDR SSIM | LDR LPIPS | Near-sat MSE | HDR μ PSNR | HDR μ SSIM | HDR μ LPIPS | Log-HDR PSNR | Sat Log-HDR PSNR | Depth-Warp L1 | Temporal Flicker | FPS | Memory GiB | Train s | Params M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla 3DGS | 40.1680 | 0.9855 | 0.0179 | 0.00000529 | 14.4545 | 0.8594 | 0.2652 | 15.4243 | 10.5004 | 0.00111709 | 0.00002280 | 905.6614 | 0.0763 | 68.2927 | 5.3032 |
| 2D-to-3D (Offline) | 29.6877 | 0.9696 | 0.0506 | 0.00007852 | 15.3063 | 0.8796 | 0.2229 | 15.6339 | 10.7105 | 0.00120379 | 0.00003269 | 977.1076 | 0.0661 | 79.1180 | 4.5030 |
| 3D-to-2D (Post-Proc) | 29.6074 | 0.9692 | 0.0477 | 0.00007870 | 15.4254 | 0.8810 | 0.2182 | 15.6785 | 10.7553 | 0.00384562 | 0.00105916 | 25.7504 | 0.9896 | 68.2927 | 111.2360 |
| Dual-SH (PriorGS-style) | 40.5952 | 0.9864 | 0.0175 | 0.00000480 | 14.4539 | 0.8598 | 0.2645 | 15.4244 | 10.5005 | 0.00111724 | 0.00002344 | 713.4559 | 0.0913 | 77.2909 | 9.5750 |
| Ours (LREE +1 EV) | 40.1189 | 0.9853 | 0.0190 | 0.00007841 | 14.8707 | 0.8671 | 0.2279 | 15.5624 | 10.6392 | 0.00115830 | 0.00002197 | 222.9170 | 0.1869 | 112.8378 | 6.7221 |

![多档重曝光](outputs/baseline_compare_15k_report/multi_ev_comparison_bear_exp4.png)
[96 帧轨迹](outputs/baseline_compare_15k_report/trajectory_compare_bear_exp4.mp4)

![核心指标](outputs/baseline_compare_15k_report/metric_comparison.png)

## LaTeX 主表

以下需使用 `\usepackage{booktabs}`，粗体为最优、下划线为次优。

```latex
\begin{table*}[t]
\centering
\small
\begin{tabular}{llrrrrrr}
\toprule
Scene & Method & LDR PSNR $\uparrow$ & HDR $\mu$ PSNR $\uparrow$ & Sat. Log PSNR $\uparrow$ & Warp L1 $\downarrow$ & Flicker $\downarrow$ & FPS $\uparrow$ \\
\midrule
\texttt{chair\_exp4} & Vanilla 3DGS & \textbf{32.5797} & 17.1456 & 16.4125 & \textbf{0.00365909} & 0.00002714 & \textbf{730.0727} \\
 & 2D-to-3D (Offline) & 27.2527 & \textbf{18.3416} & \textbf{16.8180} & 0.00443792 & \textbf{0.00002537} & \underline{725.4667} \\
 & 3D-to-2D (Post-Proc) & 27.5712 & \underline{18.2903} & \underline{16.8118} & 0.00558569 & 0.00053603 & 25.7050 \\
 & Dual-SH (PriorGS-style) & \underline{32.2047} & 17.5336 & 16.6061 & \underline{0.00387267} & \underline{0.00002654} & 527.6113 \\
 & Ours (LREE +1 EV) & 31.4494 & 17.5598 & 16.6582 & 0.00461545 & 0.00003298 & 207.9641 \\
\midrule
\texttt{bear\_exp4} & Vanilla 3DGS & \underline{40.1680} & 14.4545 & 10.5004 & \textbf{0.00111709} & \underline{0.00002280} & \underline{905.6614} \\
 & 2D-to-3D (Offline) & 29.6877 & \underline{15.3063} & \underline{10.7105} & 0.00120379 & 0.00003269 & \textbf{977.1076} \\
 & 3D-to-2D (Post-Proc) & 29.6074 & \textbf{15.4254} & \textbf{10.7553} & 0.00384562 & 0.00105916 & 25.7504 \\
 & Dual-SH (PriorGS-style) & \textbf{40.5952} & 14.4539 & 10.5005 & \underline{0.00111724} & 0.00002344 & 713.4559 \\
 & Ours (LREE +1 EV) & 40.1189 & 14.8707 & 10.6392 & 0.00115830 & \textbf{0.00002197} & 222.9170 \\
\midrule
\bottomrule
\end{tabular}
\caption{Tier 1 baseline comparison at 400$\times$400 and 15k steps.}
\end{table*}
```
