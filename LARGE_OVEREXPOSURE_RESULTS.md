# 大过曝区域多视角测试报告

实验日期：2026 年 11 月 25 日。扫描本机 8 个 HDR-GS 合成场景、每场景 5 档已有曝光，共 40 个候选条件，依据训练 LDR 的过曝覆盖率选择 bear 第 4 档和 chair 第 4 档。没有人工提升曝光或生成新图像，原图与 EXR 均来自已有数据。

**主要结果：更大过曝区域没有自动解决端到端训练的 LDR 退化。** 同预算修复组在 bear、chair 上的 LDR 分别退化 1.1752、0.8997 dB，均未达到原 0.3 dB 容限。chair 的冻结追加 1k 组改善最明确：HDR μ-law PSNR 提高 0.4248 dB、饱和区 Log-HDR PSNR 提高 0.2472 dB，LDR 只退化 0.2324 dB；但它使用了 7k 预训练加 1k 的预算，属于解耦诊断，不能替代同预算结论。

| 条件 | 过曝像素占比 | 全 RGB 截断像素占比 | 截断通道占比 | 尺度对齐有效像素占比 |
| --- | ---: | ---: | ---: | ---: |
| 原 dog 第 3 档 | 0.264% | 0.180% | 0.221% | 74.162% |
| bear_exp4 | 7.792% | 6.366% | 7.048% | 56.608% |
| chair_exp4 | 3.523% | 0.378% | 1.603% | 51.444% |

过曝像素定义为至少一个线性 RGB 通道达到 0.985，统计在实际 256px 训练输入上进行。场景选择仅使用训练 LDR，不依据留出 HDR 指标。每个条件均为 30 个训练视角、5 个留出视角。

![选中场景的训练图像及红色截断区域标记](outputs/overexposure_report_20261125/selected_overexposure_examples.png)

图中红色仅标记达到阈值的像素，没有改动实验输入。原始训练图片示例：

- bear_exp4：[12_4.png](/home/intern/HDR-GS/data_hdr/synthetic/bear/images/12_4.png)（8.14%）、[4_4.png](/home/intern/HDR-GS/data_hdr/synthetic/bear/images/4_4.png)（8.13%）、[13_4.png](/home/intern/HDR-GS/data_hdr/synthetic/bear/images/13_4.png)（8.13%）、[5_4.png](/home/intern/HDR-GS/data_hdr/synthetic/bear/images/5_4.png)（8.13%）。
- chair_exp4：[3_4.png](/home/intern/HDR-GS/data_hdr/synthetic/chair/images/3_4.png)（4.77%）、[4_4.png](/home/intern/HDR-GS/data_hdr/synthetic/chair/images/4_4.png)（4.74%）、[5_4.png](/home/intern/HDR-GS/data_hdr/synthetic/chair/images/5_4.png)（4.64%）、[2_4.png](/home/intern/HDR-GS/data_hdr/synthetic/chair/images/2_4.png)（4.61%）。

## 统一协议下的结果

| 场景 | 方法 | LDR PSNR | LDR SSIM | HDR μ PSNR | HDR μ SSIM | 饱和 Log PSNR | 近饱和 MSE | 基础图最大值均值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bear_exp4 | 无先验 7k | 40.5773 | 0.987295 | 14.4572 | 0.835554 | 10.1269 | 0.00002646 | 1.104116 |
| bear_exp4 | 修复 7k | 39.4020 | 0.984436 | 14.7106 | 0.842355 | 10.2043 | 0.00006313 | 1.018590 |
| bear_exp4 | 冻结 7k 加 1k | 40.1500 | 0.986286 | 14.7087 | 0.843259 | 10.2034 | 0.00005307 | 1.104116 |
| chair_exp4 | 无先验 7k | 32.0462 | 0.941402 | 17.2257 | 0.795521 | 16.0683 | 0.00069912 | 1.249784 |
| chair_exp4 | 修复 7k | 31.1465 | 0.929122 | 17.2865 | 0.793682 | 16.0965 | 0.00084562 | 1.049438 |
| chair_exp4 | 冻结 7k 加 1k | 31.8137 | 0.939502 | 17.6504 | 0.806714 | 16.3155 | 0.00081896 | 1.249784 |

PSNR 单位为 dB。近饱和区域沿用最大通道位于线性 `(0.8900055,0.999)` 的像素定义，对 RGB 平方误差汇总平均。HDR 评测使用相同的未饱和曝光对齐、GT 每视角 P99、μ=5000 与 Log-HDR 峰值规则；饱和区指标仍使用旧像素掩码，未因训练改用逐通道掩码而改变评测区域。

bear_exp4 在相同 7k 预算下，修复组相对无先验：LDR PSNR -1.1752 dB，HDR μ-law PSNR +0.2534 dB，饱和区 Log-HDR PSNR +0.0774 dB。LDR 退化仍超过 0.3 dB。

chair_exp4 在相同 7k 预算下，修复组相对无先验：LDR PSNR -0.8997 dB，HDR μ-law PSNR +0.0609 dB，饱和区 Log-HDR PSNR +0.0281 dB。LDR 退化仍超过 0.3 dB。

![同场景三组 PSNR 对比](outputs/overexposure_report_20261125/metric_comparison.png)

![同一留出视角的 LDR 输入 GT 与三种预测](outputs/overexposure_report_20261125/heldout_hdr_comparison.png)

留出对比图每场景取过曝占比最大的一个留出 LDR，量化结果仍统计全部 5 个留出视角。GT 和三种 HDR 预测共用 GT P99，并使用各自保存的评测曝光对齐系数进行 μ-law 显示；未对每张预测单独调亮。

## 渐进阶段信号

| 场景 | 方法 | 第一步有效 EV | 第二步有效 EV | 第三步有效 EV |
| --- | --- | ---: | ---: | ---: |
| bear_exp4 | 无先验 7k | 0.007048 | 0.000277 | 0.000021 |
| bear_exp4 | 修复 7k | 0.061935 | 0.093038 | 0.034061 |
| bear_exp4 | 冻结 7k 加 1k | 0.088369 | 0.000692 | 0.000101 |
| chair_exp4 | 无先验 7k | 0.019114 | 0.024520 | 0.028162 |
| chair_exp4 | 修复 7k | 0.019851 | 0.012124 | 0.045536 |
| chair_exp4 | 冻结 7k 加 1k | 0.066352 | 0.067939 | 0.019214 |

有效 EV 为旧饱和像素区域内的 `delta × soft_mask / ln(2)`，先逐视角求均值，再对视角等权平均。

bear_exp4 中真正参与逐通道蒸馏的 RGB 元素占比为 7.048%；这些元素中，最终教师超过 3.0、使第三阶段仍有新增目标的比例为 0.000%。

chair_exp4 中真正参与逐通道蒸馏的 RGB 元素占比为 1.603%；这些元素中，最终教师超过 3.0、使第三阶段仍有新增目标的比例为 29.595%。

bear 的过曝面积更大，但教师亮度扩展有限，第三阶段没有新增目标；chair 的过曝面积略小，却有约 29.6% 的受监督通道获得第三阶段新增信号。这支持同时检查过曝面积与教师恢复范围，不能只按白色区域大小判断逐档位监督是否充分。

## 配置与可比性

无先验与修复组均从头训练 7,000 步，seed=0、256px、latent=16、hidden=32、K=3、每步最多 2 EV、软掩码阈值 0.90、sharpness=40、α=0.05；warmup=500，最多初始化 5,000 个已有 SfM 点，上限 50,000，增密窗口 `[200,4000)`、间隔 100。bear 原始 SfM 只有 2,926 个点，实际初始化使用全部 2,926 个；chair 使用 5,000 个。

修复组使用逐通道阈值 0.985、β=0.1、阶段权重 0.2/0.3/0.5、final_progressive 目标与上限 1.5/3.0、base-upper 权重 0.1、蒸馏 base detach，共识关闭。冻结组从同场景无先验 7k 权重初始化，以新优化器追加 1k，只训练 latent 与解码器，warmup=0，禁用增密和基础参数更新；其总训练预算为 8k，不能视为同预算对照。

独立数据副本只重写 COLMAP 图像文件名，将同一视角对应到实际第 4 档 PNG；相机矩阵、点云和训练留出划分逐元素核查一致。原始图像、原始 COLMAP、旧实验输出均保持不变。每个教师缓存只包含训练视角，训练不读取 EXR。

当前核心源码与已通过 42 项测试的版本一致。六组训练均完成且无数值失败，留出循环输出无单调性违规；冻结组基础参数逐元素保持不变。本轮为两个场景、单一随机种子，结果不构成跨种子统计显著性证据。

## 产物

- [全部 40 个候选条件及逐视角占比](outputs/overexposure_report_20261125/exposure_scan.json)
- [选中图像路径与元数据映射](outputs/overexposure_report_20261125/selected_scenes.json)
- [完整指标与审计](outputs/overexposure_report_20261125/results.json)
- [指标 CSV](outputs/overexposure_report_20261125/metrics.csv)
- [复现命令](outputs/overexposure_report_20261125/commands.sh)
- [运行记录](outputs/overexposure_report_20261125/manifest.json)
