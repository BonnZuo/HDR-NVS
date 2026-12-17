# HDR-NVS Idea 1

16D 闭环 +1 EV LREE 的六组 10k 实验见 [LREE_1EV_RESULTS.md](LREE_1EV_RESULTS.md)。训练用 `--decoder-type lree_1ev`，默认 K=3、channel 软掩码 0.90/40、每步增益上限 1 EV；`--prior-target-mode ev1_progressive` 在最终教师曝光对齐后构造 2/4/8 阶梯目标。推理用 `render.py --infer-steps 4` 外推，省略时沿用训练 K。可通过 `--benchmark-repeats 20` 测量完整光栅化与解码耗时。完整命令、有效 EV 分布和冻结审计位于 `outputs/lree_1ev_report/`；`scripts/run_lree_1ev.py` 拒绝覆盖已存在的实验目录。

同预算两阶段自动冻结与逐通道解码器软掩码的六组 7k 实验见 [TWOSTAGE_7K_RESULTS.md](TWOSTAGE_7K_RESULTS.md)，包括统一 EXR 指标、Go 核查、边界 checkpoint 审计和复现命令。

大过曝区域测试已完成，见 [测试报告](LARGE_OVEREXPOSURE_RESULTS.md)。扫描 8 场景共 40 个曝光条件后，选取 bear 第 4 档、chair 第 4 档（训练过曝像素占比 7.79%、3.52%，原 dog 第 3 档为 0.264%）。两场景各完成无先验 7k、修复 7k、冻结追加 1k；同预算端到端组仍有 LDR 退化，chair 冻结组 HDR μ-law 提高 0.425 dB、LDR 退化 0.232 dB。原图、过曝掩码、统一显示的留出 HDR 对比及完整指标均在报告中。

逐通道截断掩码、未截断通道 HDR L1、基础分支软上界、蒸馏 base detach、冻结基础高斯及最终教师渐进目标已实现，见 [轻量修复 1k 诊断报告](RECURRENTHDR_DISTILLATION_FIX_RESULTS.md)。42 项测试通过；冻结旧 7k 基础模型再训练 1k，LDR/HDR μ-law PSNR 为 38.5352/19.6835 dB（原基线 39.1739/19.6392），尚未达到 LDR 退化 ≤0.3 dB。端到端从头 1k 为 31.3997/19.6212 dB，仅作为短训诊断。

修复默认关闭，旧配置回退为 `--distill-mask-mode pixel_any --base-upper-weight 0 --prior-target-mode native_steps`，detach/freeze 默认 false。新实验使用 `--distill-mask-mode channel --channel-sat-threshold 0.985 --prior-target-mode final_progressive --progressive-caps 1.5,3.0`；可选 `--base-upper-weight 0.1 --detach-base-in-distill`。`--init-checkpoint` 仅初始化权重，重建优化器并从 step=0 开始；`--resume` 保留训练状态和原计数。`--freeze-base-gs` 冻结基础参数并关闭增密、透明度重置和 SH 升阶，要求 warmup/stage1=0。base detach 只阻断蒸馏对 SH 的直接梯度；几何仍可经 latent 路径更新，完全冻结需用 freeze。具体命令见 [commands.sh](outputs/recurrenthdr_fix_report/commands.sh)。

本轮正式中文总结见 [RecurrentHDR 逐档位蒸馏实验报告](RECURRENTHDR_DISTILLATION_RESULTS.md)（[HTML 阅读版](outputs/distill_report/experiment_report_zh.html)）。该报告纳入了教师阶段与 LDR 前向一致性的补充诊断，区分实测结果和待验证机制。

按 [recurrenthdr_hdr.md](recurrenthdr_hdr.md) 实现并完成四组 RecurrentHDR 蒸馏 7k 实验，见 [完整实验报告](outputs/distill_report/report.html)、[指标 CSV](outputs/distill_report/metrics.csv) 和 [验收数据](outputs/distill_report/results.json)。结论为 **No-Go**：完整方法相对 `pilot_C_fix_7k` 的 HDR μ-law PSNR 提升 0.708 dB、饱和区 Log-HDR PSNR 提升 0.654 dB，但线性 LDR PSNR 从 39.174 降至 31.275 dB，且未超过 CNN 蒸馏组；第 3 步有效增量仍接近零。33 项测试通过，旧实验文件哈希不变，两个旧基线共 10 张 HDR 数组重新渲染后逐元素一致。

新增 `scripts/prepare_recurrent_hdr_priors.py` 仅导出 30 个训练视角的三个阶段；为满足固定 K=3，使用 RecurrentHDR 的 `force_steps=True`（默认提前停止的诊断缓存另存）。教师推理使用 `/home/intern/RecurrentHDR/.venv/bin/python`，3DGS 训练和测试使用原 `instanthdr` 环境。所有新训练组使用 warmup=500。`--prior-dir` 为空时关闭蒸馏；`--prior-mode final_only` 仅监督最后一步，`--consensus-start-step 0` 关闭共识权重。训练不读取 EXR。

`render.py --gt-hdr-dir <exr目录>` 启用评测：在 LDR 所有通道均处于 `[0.05,0.85]` 的像素上对齐预测曝光，以每视角 GT 的 RGB P99 统一归一化 μ-law 指标；Log-HDR PSNR 的数据范围为该视角 `log1p(GT最大值)`，全图和饱和区共享。此协议与旧 Phase 2 固定峰值评测不同，数值不可直接混比。可复现命令、源码快照、权重哈希、测试及训练日志均保存在 `outputs/distill_report/`；本轮没有额外调参。

ConvGRU 掩码参数化与 decoder/latent warmup 改进已完成，见 [CONVGRU_LOG_EV_FIX_RESULTS.md](CONVGRU_LOG_EV_FIX_RESULTS.md)。26 项测试通过；3k 修复组仍比原 CNN 低 0.480 dB，7k 修复组与同预算 CNN 仅差 0.023 dB，未饱和区曝光响应明显降低。

初版 ConvGRU + Log-EV 小规模验证见 [CONVGRU_LOG_EV_RESULTS.md](CONVGRU_LOG_EV_RESULTS.md)：当时 K=3 留出 PSNR 比 CNN 低 0.512 dB，按预设标准判定 No-Go。

SH3 / 全隐特征 / SH0 三组正式消融已完成，见 [SH_ABLATION_RESULTS.md](SH_ABLATION_RESULTS.md)（含收敛曲线、显存/速度、分量图与连续轨迹视频）。

Phase 2 的伪 HDR、两阶段训练、HDR 评估、消融与基线结果见 [PHASE2_RESULTS.md](PHASE2_RESULTS.md)。下文保留 Phase 1 的设计与复现记录。

按 `hdr_nvs_architecture_design.md` 实现的可训练项目：

```text
GaussianModel: xyz / SH / opacity / scale / rotation / specular_latents
   -> SH 转 RGB，与 latent 拼成 [N, 3+C]
   -> gsplat 共享可微 alpha 合成 -> [1,H,W,3+C]
   -> base RGB + SpecularDecoder(latent, 世界坐标逐像素射线)
   -> HDR（非负、无上限）-> clamp(0,1) -> LDR 重建损失
                              + 未饱和区域残差正则
```

这是独立的 3DGS 风格实现，没有修改相邻的 HDR-GS、InstantHDR 或已有环境。多通道后端采用 gsplat，而非修改 Graphdeco `diff-gaussian-rasterization` 的 CUDA 源码；两者不是可直接替换的绑定。gsplat 官方提供 [N 维特征光栅化接口](https://docs.gsplat.studio/main/apis/rasterization.html)。RGB 和 latent 使用同一次渲染的几何、可见性、透明度与排序。

## 设计中的明确选择

- 默认 `latent_dim=16`，也支持 32；latent 从零初始化，独立 Adam 参数组采用指数学习率调度。
- `SpecularDecoder` 为输入卷积、3 个残差块、输出卷积和 Softplus。文档没有给出概率编码器、重参数化或 KL 项，因此这里实现的是确定性 CNN，不能称为完整 VAE。
- 解码器初始输出约 0.01，输出头权重保持非零，让第一步梯度能回传到 latent，减少初始化时 clamp 饱和。
- 用逐像素、世界坐标、从相机指向场景的单位射线条件化解码器，支持相机平移和旋转；SH 也使用该方向约定。
- 一个像素任意 RGB 通道超过阈值就视为饱和，整个像素免除高光残差正则；其他像素的残差受惩罚。
- 默认残差正则取整幅图像的 **mean**，让 `alpha=0.05` 不随分辨率增加。`--reg-reduction sum` 对应原文的求和版本。
- 默认把输入 PNG/JPEG 当作 sRGB，先转线性，再计算 `clamp(base+specular)` 与损失；阈值 `0.95` 也从输入色彩空间转到线性。已经线性编码的输入请用 `--color-space linear`。sRGB 只是已知响应函数的近似；不包含未知相机响应、自动曝光或白平衡估计。
- PNG 预览经过线性到 sRGB 转换，`*_hdr.npy` 始终是未截断的线性 RGB float32 `[H,W,3]`。`*_tonemapped.png` 使用 `HDR/(1+HDR)` 后再转 sRGB，仅用于显示。

## 文件

| 文件 | 功能 |
| --- | --- |
| `hdr_nvs/gaussian_model.py` | 高斯属性、latent、学习率、克隆/分裂/裁剪、Adam 状态迁移、PLY |
| `hdr_nvs/renderer.py` | SH、任意通道联合光栅化、解码、HDR/LDR 合成 |
| `hdr_nvs/decoder.py` | 视图条件化非负残差 CNN |
| `hdr_nvs/losses.py` | L1、SSIM、掩码正则，支持 mean/sum |
| `hdr_nvs/data.py` | COLMAP 二进制/文本、Blender、色彩空间、留出视角 |
| `hdr_nvs/checkpoint.py` | 模型、两个优化器、增密统计、随机状态的保存和恢复 |
| `train.py` / `render.py` | 联合训练 / 留出或自定义新视角导出 |
| `tests/test_core.py` | CPU 与真实 CUDA 自动测试 |
| `scripts/audit_run.py` | 初始化对照、续训对照、新视角 HDR 与可视化报告 |

## 环境与测试

当前机器已验证的解释器：

```bash
cd /home/intern/HDR-NVS_Idea1
PY=/home/intern/miniconda3/envs/instanthdr/bin/python
OMP_NUM_THREADS=2 "$PY" -m unittest discover -s tests -v
```

该环境为 PyTorch 2.2.0+cu121、gsplat 1.4.0+pt22cu121、RTX 4090。系统默认 `python` 没有 PyTorch；请用上述解释器。没有改动这个环境的包。

新环境需先安装与 CUDA/驱动兼容的 PyTorch，再安装 `requirements.txt`。gsplat 没有匹配的预编译扩展时需要 CUDA toolkit 和编译器。本项目没有假装可训练的 CPU 光栅化替代品；无 CUDA 时可运行核心 CPU 测试，3 项 CUDA 测试会跳过。

## 数据

COLMAP 格式：

```text
scene/
  images/...
  sparse/0/{cameras,images,points3D}.bin  # 或 .txt
```

支持 `PINHOLE` / `SIMPLE_PINHOLE`。其他模型必须先用 COLMAP 去畸变，不能忽略畸变系数。`--eval-every 8` 按文件名排序后每 8 张留出一张；`0` 表示不留出。SfM 点云用于几何初始化，留出的是图像监督，不是完全隔离的 SfM 重建。

Blender/NeRF 格式使用 `transforms_train.json`（或 `transforms.json`）及可选的 `transforms_test.json`；OpenGL camera-to-world 在读取时转 OpenCV。没有 SfM 点云时使用场景范围内随机点初始化；需要合适的相机尺度及足够训练步数。RGBA 在线性空间合成到黑色背景，白色背景用 `--white-background`。

**所有训练视角必须是相同曝光。** 如果数据有多种曝光，用 `--image-glob` 选择一种；该程序不自动推断曝光。当前 dog 的 COLMAP 元数据注册的是 `*_3.png`，以下只读取这一档，不读取 EXR 或其他曝光图像。

## 复现已执行的短训

```bash
OMP_NUM_THREADS=2 "$PY" train.py \
  --source /home/intern/HDR-GS/data_hdr/synthetic/dog \
  --output outputs/dog_smoke --image-glob '*_3.png' \
  --max-dimension 128 --initial-points 3000 --max-points 6000 \
  --iterations 150 --densify-from 20 --densify-until 120 \
  --densify-interval 20 --save-every 100 --log-every 10

OMP_NUM_THREADS=2 "$PY" render.py \
  --checkpoint outputs/dog_smoke/checkpoint_000150.pt \
  --output outputs/dog_smoke/test_renders
```

正式实验可提高分辨率、点数和训练步数，例如：

```bash
OMP_NUM_THREADS=2 "$PY" train.py \
  --source /path/to/scene --output outputs/full \
  --iterations 30000 --max-dimension 800 \
  --initial-points 10000 --max-points 1000000
```

`--iterations` 是包含已完成步数的总步数。默认每 1,000 步提高一级 SH，每 100 步增密，增密窗口为 500 到 15,000 步；每 3,000 步重置透明度。重置间隔为 0 时禁用。达到 `--max-points` 后限制生长。先应用当前梯度再替换拓扑参数，保留存活高斯的 Adam 矩，新生子高斯的矩清零。

完整续训需要 `.pt` checkpoint；PLY 包含所有高斯属性及 latent，但不含解码器、优化器、激活 SH 阶数或训练统计。`load_ply()` 可导入普通 3DGS PLY，此时 latent 初始化为零；带 latent 的 PLY 要求维度匹配。完整模型不能仅靠 PLY 渲染。

续训时重复原训练配置，并添加 `--resume`，例如在上面的短训命令中改用 `--output outputs/dog_resume --resume outputs/dog_smoke/checkpoint_000100.pt`。高斯学习率沿用 checkpoint 中保存的原始调度；不会因恢复而重新开始或自动延长调度。相机/色彩空间/损失配置的无意变动会报错。checkpoint 使用 `torch.load`，只加载可信文件。

```bash
OMP_NUM_THREADS=2 "$PY" scripts/audit_run.py \
  --checkpoint outputs/dog_smoke/checkpoint_000150.pt \
  --resumed outputs/dog_resume/checkpoint_000150.pt \
  --output outputs/validation
```

## 自定义新视角

`render.py --cameras cameras.json` 接收下列列表。矩阵是 OpenCV 世界到相机变换，内参单位是当前输出像素；可以只提供相机，不需要目标图像。

```json
[
  {
    "name": "novel_0000",
    "width": 128,
    "height": 128,
    "intrinsics": [[100,0,64],[0,100,64],[0,0,1]],
    "world_to_camera": [[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]
  }
]
```

验证脚本已经根据真实相机生成可用的 `outputs/validation/novel_cameras.json`：

```bash
OMP_NUM_THREADS=2 "$PY" render.py \
  --checkpoint outputs/dog_smoke/checkpoint_000150.pt \
  --cameras outputs/validation/novel_cameras.json \
  --output outputs/novel_cli
```

## 结论边界

单曝光截断监督不决定饱和像素的真实辐射值。`clamp` 在超过 1 的区域梯度为零，而设计又免除了该区域的残差正则，因此预测 1.1 和 100 都可能匹配同一个白色像素。这里没有添加未指定的 HDR 先验、多曝光监督、预训练 VAE 或 KL 约束。

测试证明可微链路、拓扑维护、保存恢复、新视角输出与 LDR 学习有效；**HDR 大于 1 不代表恢复了正确的 HDR 强度**。HDR 定量准确性仍需独立 HDR 真值、曝光标定及指标验证。150 步低分辨率短训不是最终收敛结果，也没有证明相较其他 HDR 方法更优。实测数据和产物见 [VALIDATION.md](VALIDATION.md)。
