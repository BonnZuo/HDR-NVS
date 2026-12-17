# 验证记录

验证日期：2026-11-18。全部命令在 `/home/intern/HDR-NVS_Idea1` 执行，未修改其他项目和现有 Python 环境。

## 环境

- Python：`/home/intern/miniconda3/envs/instanthdr/bin/python`（Python 3.10）
- PyTorch：2.2.0+cu121
- gsplat：1.4.0+pt22cu121，已有可运行的 CUDA 扩展
- GPU：NVIDIA GeForce RTX 4090
- 训练及评估设置 `OMP_NUM_THREADS=2`

## 自动测试

命令：

```bash
OMP_NUM_THREADS=2 /home/intern/miniconda3/envs/instanthdr/bin/python \
  -m unittest discover -s tests -v
```

结果：**11 项全部通过，8 项核心测试、3 项真实 CUDA 测试，无跳过**。原始输出：[unittest.log](outputs/validation/unittest.log)。

| 验证点 | 结果 |
| --- | --- |
| 解码器形状、非负输出、视图条件、latent 反传 | 通过 |
| 饱和像素掩码、未饱和正则、clamp 截断梯度 | 通过 |
| 世界坐标射线、色彩空间往返 | 通过 |
| Adam 初始化前/后克隆、分裂、裁剪的 latent 对齐 | 通过 |
| 存活高斯 Adam 矩保留、新生高斯矩清零、可继续更新 | 通过 |
| 点数预算、全裁剪保护、透明度重置 | 通过 |
| PLY 属性及 latent 往返保存 | 通过 |
| checkpoint 模型、两个优化器及随机状态恢复 | 通过；CPU 下一步更新逐元素完全一致 |
| COLMAP 文本、Blender 相机转换、RGBA 线性合成 | 通过 |
| 16/32 维 latent 的 19/35 通道 CUDA 光栅化 | 通过；RGB 与独立 3 通道渲染一致 |
| 位置、SH、缩放、旋转、透明度、latent、解码器梯度 | 有限且非零；屏幕空间梯度可取得 |
| 自写 SH 0–3 阶与 gsplat CUDA SH 对照 | 通过 |
| 合成三视角联合训练 90 步 | 损失约 0.2660 → 0.0341 |
| HDR > 1、LDR <= 1、checkpoint 恢复后新视角渲染 | 通过；恢复前后 HDR 输出逐元素一致 |

合成 HDR > 1 的断言显式设置解码器输出头，仅证明数值范围、截断和序列化行为。它不是高光辐射恢复准确性的证据。

`compileall` 和训练/渲染命令行帮助均通过。

## 实际场景短训

数据：`/home/intern/HDR-GS/data_hdr/synthetic/dog`，只选择 COLMAP 注册的固定曝光 `*_3.png`。未加载 EXR 或其他曝光的图像。COLMAP 二进制加载在本次训练中得到验证。

训练参数：最长边 128，初始 3,000 个 SfM 点，点数上限 6,000，latent 16，decoder hidden 32，150 步；增密窗口 `[20,120)`，每 20 步执行。按文件名排序每 8 张留出一张，共 **30 训练视角 / 5 留出视角**。损失在 sRGB 转换后的线性空间计算，正则采用 mean。

| 指标 | 初始化 | 第 150 步 |
| --- | ---: | ---: |
| 留出视角平均 LDR PSNR（线性 RGB） | 9.5353 dB | **23.5769 dB** |
| 留出视角平均 LDR SSIM（线性 RGB） | 0.2439 | **0.8492** |
| 高斯数量 | 3,000 | 5,968 |
| 记录的训练总损失 | 第 1 步 0.34481 | 0.06348 |

训练视角随机抽样，因此首末损失不是同一幅图像的比较。留出指标为相同 5 个固定视角、各视角指标的算术平均，更适合判断学习是否有效。SfM 点云由已有重建提供，留出指图像没有参与重建损失。

逐视角数据：[audit.json](outputs/validation/audit.json)。

![留出视角对照](outputs/validation/heldout_comparison.png)

四列为目标 LDR、初始化预测、150 步预测、预测 HDR 经 `HDR/(1+HDR)` 显示。当前仍有明显模糊，属于短训结果。

![训练曲线](outputs/validation/training_curves.png)

## 断点续训

由连续训练的第 100 步 checkpoint 恢复，使用相同配置继续至第 150 步；第 110 步仍实际执行了一次拓扑更新。模型、Adam 状态、增密统计和随机状态均包含在 checkpoint 中。

- 连续训练：平均留出 PSNR **23.57688 dB**。
- 断点续训：平均留出 PSNR **23.57758 dB**。
- 两次预测的线性 LDR 像素 RMSE：**0.0004270**。
- CUDA 光栅化梯度累加存在浮点顺序差异，本项目不保证训练轨迹逐位一致。CPU 优化器状态测试以及固定模型的 checkpoint 渲染往返测试是严格一致的。

## HDR 与新视角导出

`render.py` 已实际导出 5 个留出视角的 `.npy`、LDR PNG、tone-mapped PNG 和目标图像。留出视角预测 HDR 最大值范围为 **2.855–3.017**。

另将真实相机沿其局部右方向移动场景 extent 的 2.5%，构造没有目标图像的新位姿。验证脚本和独立的 `render.py --cameras` 命令均完成渲染：

- [novel_cameras.json](outputs/validation/novel_cameras.json)
- [未截断 HDR 数组](outputs/novel_cli/0000_novel_hdr.npy)：float32、`[128,128,3]`，范围约 **[0.00843, 2.90330]**。
- [新视角显示预览](outputs/novel_cli/0000_novel_tonemapped.png)
- [新视角导出记录](outputs/novel_cli/metrics.json)

## 可交付产物

- 训练 checkpoint：[checkpoint_000150.pt](outputs/dog_smoke/checkpoint_000150.pt)
- 第 100 步 checkpoint：[checkpoint_000100.pt](outputs/dog_smoke/checkpoint_000100.pt)
- 续训 checkpoint：[checkpoint_000150.pt](outputs/dog_resume/checkpoint_000150.pt)
- 高斯 PLY：[point_cloud.ply](outputs/dog_smoke/point_cloud.ply)
- 训练配置与日志：[config.json](outputs/dog_smoke/config.json)、[train_metrics.jsonl](outputs/dog_smoke/train_metrics.jsonl)
- 留出视角导出目录：`outputs/dog_smoke/test_renders/`

## 未验证的结论

本次验证证明实现可以训练、优化 latent 与几何、维护动态拓扑、恢复训练并输出超过 1 的新视角图像。没有执行完整 30,000 步实验、与其他方法的消融对比，或利用独立 HDR 真值评测。没有量化大场景性能、跨 GPU 确定性或不同相机响应下的准确性。

尤其是，饱和区域的真实辐射强度无法由此单曝光损失唯一确定；输出数值超过 1 以及 LDR 指标改善，都不能单独证明正确恢复了 HDR。后续若要证明 HDR 恢复能力，需要另行设计可辨识的监督或先验，并进行 HDR 真值评估。
