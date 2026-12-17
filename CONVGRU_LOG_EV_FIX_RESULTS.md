# ConvGRU 掩码与 Warmup 改进验证

2026-11-24，Asia/Shanghai。已完成参数化、warmup、向后兼容测试，以及用户指定的三组独立训练和各 5 个留出视角导出。

**结论：3k 修复组仍未达到距原 CNN 0.3 dB 以内的要求；7k 修复组与相同预算的 CNN 仅差 0.0229 dB。** 未饱和区平均原始 Δe 和实际生效的曝光增量均明显降低，但局部边缘响应没有完全消失。

## 定量对比

| 实验 | 线性 LDR PSNR / dB | SSIM | 未饱和区平均 Δe | 训练时间 / s | 峰值显存 / GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原 `pilot_A_cnn`，3k | 37.5193 | 0.986121 | N/A | 18.361 | 0.2505 |
| 原 `pilot_C_rec3_logev`，3k | 37.0076 | 0.984449 | 0.00065928 | 24.543 | 0.3470 |
| `pilot_C_fix_3k` | 37.0394 | 0.984453 | 0.00005939 | 21.316 | 0.3464 |
| `pilot_A_cnn_7k` | 39.1968 | 0.989603 | N/A | 42.590 | 0.2574 |
| `pilot_C_fix_7k` | 39.1739 | 0.989488 | 0.00005388 | 54.215 | 0.3539 |

- **3k 对比**：修复组相对原 C 提升 **0.0318 dB**，相对原 A 为 **−0.4799 dB**，仍超出 0.3 dB 的容差。
- **7k 对比**：修复组相对 7k CNN 为 **−0.0229 dB**、SSIM **−0.000115**；耗时增加约 27.3%，峰值显存增加约 0.0965 GiB。
- 三组新实验训练均未检测到 NaN/Inf；两组循环解码器在留出视角的逐像素单调性违规均为 0。

PSNR/SSIM 为 5 个留出视角的逐视角线性 LDR 指标算术均值。Δe 是**自然对数增量**，不是 EV 档数：按真实目标中的未饱和区域 RGB 元素数聚合，再对 3 步平均。监督饱和阈值仍为 sRGB 0.95 转线性的约 0.890005，与软掩码激活阈值 0.90 分开使用。

训练时间使用 `training_seconds`：训练循环墙钟时间减 checkpoint 保存时间，包含 warmup、增密、日志和逐步数值检查；排除数据读取、模型创建、最终 PLY 保存及渲染。显存为峰值已分配 CUDA 显存 `max_memory_allocated`，不含缓存保留空间及 CUDA 上下文。原两组采用已有实测值，新三组顺序运行。

![精度、损失和未饱和区生效增量对比](outputs/recurrent_fix_report/comparison.png)

## 未饱和区与边缘响应

实际累积曝光增量取 `sum_t(Δe_t × mask_t / ln2)`，可直接比较实际乘法增益对应的 EV 档数。

| 观测量 | 原 C 3k | 修复 C 3k | 修复 C 7k |
| --- | ---: | ---: | ---: |
| 未饱和区平均原始 Δe | 0.00065928 | 0.00005939 | 0.00005388 |
| 未饱和区平均累积有效 EV | 0.00081070 | 0.00001802 | 0.00003327 |

相对原 C，修复 3k 的未饱和区原始增量均值降低约 **91.0%**，实际累积有效 EV 降低约 **97.8%**。固定相同色标的 `0_3.png` 热力图显示地毯条纹和部分物体边缘的响应减弱；桌面和高亮边界仍有局部响应。均值下降不能证明所有未饱和像素均无泄漏。

![同一留出视角的输出及累计有效 EV，统一 0–0.05 EV 色标](outputs/recurrent_fix_report/edge_response_comparison.png)

修复模型第 2、3 步的平均原始 Δe 显著小于第 1 步，详见 [summary.json](outputs/recurrent_fix_report/summary.json)。这说明当前 LDR 监督下后续步骤趋于保守，尚不能据此宣称学到了理想的逐档位 HDR 层级。

## 实现与兼容性

- `RecurrentLogEVDecoder` 新构造默认值：`soft_mask_threshold=0.89`、`soft_mask_sharpness=40.0`。公式保持 `sigmoid(sharpness × (max_RGB(I) − threshold))`，参数保存在 decoder 配置和训练配置中。
- 训练 CLI 新增 `--soft-mask-threshold`、`--soft-mask-sharpness`、`--decoder-warmup-steps`。保留旧 `--soft-sat-threshold`：单独使用该旧参数时保留原来的斜率 10；显式传入新锐度可覆盖。新旧阈值参数冲突会报错。
- 旧 checkpoint 加载仅在内存补齐字段：保留其已有旧阈值；没有阈值则使用 0.85，缺失锐度使用 10，缺失 warmup 使用 0。checkpoint 版本仍为 v1，参数张量结构未改变。恢复训练时自动继承新配置，显式改变掩码参数或 warmup 长度会被拒绝。
- warmup 默认 0，不改变已有 CNN/UNet/VAE/cVAE 训练路径。开启后，`step <= warmup_steps` 跳过 decoder，HDR 等于 base，不产生 `delta_ev_steps`、mask 或曝光正则，仅计算重建损失；latent 和 decoder 关闭梯度，跳过 decoder Adam 更新，latent Adam 不推进。增密后的新 latent 参数会在下一次前向前再次执行冻结规则。
- 第 501 步自动解冻；latent 学习率与已有 `stage1_steps` 的行为一致，从解冻时开始衰减。若同时使用 `stage1_steps`，联合训练从两者较大值之后开始。没有 base RGB 的 `full_latent` 模式不支持开启 warmup，其默认路径保留。
- `render.py` 默认使用 checkpoint 的掩码参数及 warmup 状态；可显式传 `--soft-mask-threshold` / `--soft-mask-sharpness` 作推理覆盖，实际使用的配置写入渲染 `metrics.json`，不改写 checkpoint。

## 测试与运行审计

使用指定解释器和 `OMP_NUM_THREADS=2` 运行完整测试，**26/26 通过，无跳过**，见 [unit_tests.log](outputs/recurrent_fix_report/unit_tests.log)。覆盖了掩码公式、配置往返与不一致拒绝、旧格式回退，以及以下实际训练行为：

1. 带已有 Adam 动量时，warmup 内 latent 与 decoder 权重逐元素不变，梯度为 None，Adam 步数不增加。
2. 解冻后产生非零梯度并更新；CLI 在 warmup 中途恢复训练会继承冻结长度和掩码配置；warmup checkpoint 渲染跳过 decoder。
3. 原 CNN/UNet/VAE/cVAE 测试继续通过。原 CNN 和原 C 的真实 checkpoint 分别重新渲染全部 5 个留出视角，与原有 HDR 数组**逐元素完全一致**，最大绝对误差均为 0。

另核查两组新实验的第 500 步 checkpoint：latent 全零，latent Adam 尚未建状态，decoder Adam 状态为空；第 501 步日志均记录到非零 latent 梯度和恢复后的曝光正则。审计数据见 [compatibility_audit.json](outputs/recurrent_fix_report/compatibility_audit.json)。

原有全部 `outputs/pilot_*` 文件在运行前后进行了 SHA256 比对，**均未改变**。新实验目录均独立创建，未覆盖原结果。

## 复现与产物

- 数据与原 C 相同：dog、`*_3.png`、seed=0、256 px、5,000→50,000 点、latent=16、hidden=32、K=3、每步最大 2 EV、alpha=0.05，30 训练 / 5 留出视角。
- 两组修复参数均为 threshold=0.90、sharpness=40、warmup=500。3k 增密窗口为 `[200, 2000)`，7k 两组均为 `[200, 4000)`，每 100 步增密。沿用训练代码的结束点不包含约定；7k 两组均沿用 3,000 步透明度重置设置。
- 三组均从头独立训练，7k 修复组未从 3k checkpoint 延长；学习率按各自总预算设置。
- [完整运行命令](outputs/recurrent_fix_report/commands.sh)、[配置与源码哈希](outputs/recurrent_fix_report/manifest.json)、[源码快照](outputs/recurrent_fix_report/source_snapshot.tar.gz)、[原产物哈希](outputs/recurrent_fix_report/original_artifact_hashes.json)。
- [批量运行脚本](scripts/run_recurrent_fixes.py)拒绝覆盖已有输出目录；[汇总脚本](scripts/summarize_recurrent_fixes.py)和[兼容审计脚本](scripts/audit_recurrent_fixes.py)可以重新执行。
- 新目录 `outputs/pilot_C_fix_3k`、`outputs/pilot_C_fix_7k`、`outputs/pilot_A_cnn_7k` 均包含 `config.json`、训练日志、checkpoint、PLY 和 `test_renders/metrics.json`；循环组额外导出每步色调映射、曝光增量图、原始 Δe 和软掩码数组。

7k 结果支持在该设置和预算下消除明显的 LDR 精度差距；3k 验收仍失败。由于没有额外的原版 C 7k 对照，也没有单独开关各项改动的消融，本轮不能分离训练预算、增密窗口和各项修复的贡献。未引入 HDR 真值，因此仍不证明绝对 HDR 强度恢复准确。
