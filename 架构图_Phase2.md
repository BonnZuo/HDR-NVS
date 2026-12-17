# HDR-NVS 当前架构（Phase 2）

以下为 800×800、30,000 步主实验使用的 CNN 解码器配置。实线表示数据流，虚线表示训练时的监督或约束；RecurrentHDR 伪标签离线生成，推理时不需要。

```mermaid
flowchart TB
    LDR["单曝光多视角 LDR"] --> PRE["颜色空间转换 / 相机参数"]
    PRE --> GT["线性 LDR 真值"]
    PRE --> SFM["COLMAP 点云与相机"]
    SFM --> G["3D Gaussian Model\n位置 · 尺度 · 旋转 · 透明度 · SH · 16维 latent"]
    CAM["目标相机"] --> SH["SH 求值"]
    G --> SH
    G --> LAT["每个高斯的 latent"]
    SH --> CONCAT["拼接 RGB 与 latent\nN × 19"]
    LAT --> CONCAT
    CAM --> RAST["gsplat 可微光栅化\n共享投影与透明度合成"]
    CONCAT --> RAST
    RAST --> BASE["基础图像 I_base\n1 × 3 × H × W"]
    RAST --> FEAT["特征图 F_latent\n1 × 16 × H × W"]
    CAM --> RAY["世界坐标逐像素射线方向"]
    FEAT --> DEC["SpecularDecoder\n卷积 + 3 个残差块 + Softplus"]
    RAY --> DEC
    DEC --> SPEC["非负高光残差 I_spec"]
    BASE --> ADD["HDR 融合：I_base + I_spec"]
    SPEC --> ADD
    ADD --> HDR["HDR 新视角输出\n未截断线性 RGB"]
    HDR --> CLAMP["clamp 0～1"]
    CLAMP --> PRED["预测 LDR"]

    GT -.-> RECON["L1 + SSIM 重建损失"]
    PRED -.-> RECON
    GT -.-> MASK["饱和掩码\n输入空间阈值 0.95"]
    MASK -.-> REG["未饱和区域残差正则"]
    SPEC -.-> REG
    GT -.-> TEACHER["冻结的 RecurrentHDR\n离线生成伪 HDR"]
    TEACHER -.-> PSEUDO["饱和区域伪监督\nlog1p 残差 L1 + LPIPS"]
    BASE -.-> PSEUDO
    SPEC -.-> PSEUDO
    MASK -.-> PSEUDO
    GT -.-> CROSS["跨视角基础色约束\n饱和 / 未饱和 + 深度与可见性筛选"]
    G -.-> CROSS
    CAM -.-> CROSS
    RECON -.-> LOSS["联合损失 / 反向传播"]
    REG -.-> LOSS
    PSEUDO -.-> LOSS
    CROSS -.-> LOSS
    LOSS -.-> G
    LOSS -.-> DEC
```

- **阶段 1：1–5,000 步。** 高光分支关闭；冻结解码器和 latent，只优化基础高斯属性及低阶 SH，通过 LDR 重建学习场景。
- **阶段 2：5,001–30,000 步。** 开启高光分支，联合优化高斯和解码器；加入伪 HDR、LPIPS、未饱和区域正则和跨视角基础色约束。
- **伪监督细节。** 饱和区残差目标为 `max(pseudo_hdr - detach(I_base), 0)`；LPIPS 对饱和区的 HDR 图像进行约束。
- **跨视角约束。** 筛选视角 A 饱和、视角 B 未饱和、且两边近似可见的高斯，以 B 的 LDR 颜色约束 A 的基础色；不假设镜面高光本身视角不变。
- **可选消融。** 代码还支持 latent 0/32、U-Net、普通 VAE 和条件 VAE；上图对应已完成 30,000 步实验的 latent 16 + 确定性 CNN，不是 VAE。
- **已知局限。** 直接改变渲染分辨率会显著影响效果；高光辐射仍存在低估。量化结果见 [PHASE2_RESULTS.md](PHASE2_RESULTS.md)。
