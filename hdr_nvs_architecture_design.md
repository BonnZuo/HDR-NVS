# 核心技术设计文档：基于特征空间解耦与 VAE 联合解码的 HDR-NVS 架构

**文档用途**：本技术文档专为输入大模型代码助手（如 Codex、Cursor、Copilot）设计，用于指导其基于原生 3D Gaussian Splatting (3DGS) 代码库进行架构魔改，实现从**单曝光多视角 LDR 图像**到**HDR 新视角合成**的端到端训练。

---

## 1. 架构总览 (Architecture Overview)

本架构旨在解决单曝光 LDR 数据在高光区域物理截断的问题。核心思想是**特征与几何解耦**：利用 3DGS 优异的多视角几何一致性来锚定场景结构与基础漫反射色彩，同时在高斯体的属性中外挂高维“高光潜在特征”。光栅化后，通过一个轻量级的 2D VAE Decoder 将特征解码为超越 LDR 限制的高光残差，最后在图像空间融合并截断，与真实 LDR 计算损失。

**核心信息流 (Forward Pass)**：
1. 3D 高斯体 $\rightarrow$ 光栅化 $\rightarrow$ 基础 RGB 图像 ($I_{base}$) + 2D 潜在特征图 ($F_{latent}$)
2. $F_{latent}$ + 相机视角向量 $\rightarrow$ VAE Decoder $\rightarrow$ HDR 高光残差图 ($I_{specular}$)
3. 预测的 HDR 图像 $I_{hdr} = I_{base} + I_{specular}$
4. 模拟物理截断 $I_{pred\_ldr} = \text{Clamp}(I_{hdr}, 0, 1)$

---

## 2. 模块定义与张量维度 (Modules & Tensor Shapes)

### 2.1 3D 高斯模型修改 (`gaussian_model.py`)
在原生 3DGS 属性（位置、缩放、旋转、不透明度、SH）的基础上，为其添加一个新的可优化张量 `specular_latents`。
*   **属性定义**：`self._specular_latents = nn.Parameter(torch.zeros((num_points, latent_dim)))`
*   **维度建议**：`latent_dim = 16` 或 `32`（兼顾表达能力与显存消耗）。
*   **优化器分组**：在 `training_setup` 中为 `specular_latents` 添加独立的学习率调度（建议初始学习率设为 0.01）。

### 2.2 扩展可微光栅化管线 (`diff-gaussian-rasterization`)
原生 CUDA 光栅化器仅支持 3 通道 RGB 输出。需要修改绑定，使其支持任意 $N$ 通道的光栅化。
*   **输入**：将计算好的球谐函数 RGB（3 维）与 `specular_latents`（$C$ 维）在通道维度拼接，形成形状为 `[N, 3 + C]` 的特征张量传入光栅化器。
*   **输出**：光栅化器返回形状为 `[H, W, 3 + C]` 的输出。
*   **切片**：在 Python 渲染管线中将其拆分：
    *   $I_{base}$ = `out_tensor[:, :, :3]`
    *   $F_{latent}$ = `out_tensor[:, :, 3:]`

### 2.3 生成式 VAE 解码器 (`decoder.py`)
设计一个轻量级的全卷积解码网络（CNN/U-Net 风格），专门处理 2D 特征。
*   **输入**：$F_{latent}$ (形状 `[B, C, H, W]`)。为了实现视图相关的镜面高光，可以将当前相机的观察方向向量（View Direction, 广播为 `[B, 3, H, W]`）与 $F_{latent}$ 沿通道维度拼接。
*   **网络结构**：3 到 4 层带有残差连接（Residual Block）的 $3\times3$ 卷积层，配合 LeakyReLU 激活函数。
*   **输出头**：最后一层卷积输出 3 通道的高光残差 $I_{specular}$。
*   **激活约束**：由于是发光的高光残差，物理上必须非负。输出层需通过 `Softplus` 或 `ReLU` 激活函数，确保 $I_{specular} \ge 0$。

### 2.4 图像融合与物理截断 (`render_pipeline`)
*   **合成 HDR**：$I_{hdr} = I_{base} + I_{specular}$ （此时 $I_{hdr}$ 的像素值可能远大于 1.0）。
*   **色调映射/物理截断**：由于真实 Ground Truth 是单曝光 LDR（最高值为 1.0 或 255），必须模拟相机的过曝截断：
    *   $I_{pred\_ldr} = \text{torch.clamp}(I_{hdr}, \text{min}=0.0, \text{max}=1.0)$

---

## 3. 损失函数与监督机制 (Loss Functions & Supervision)

为了防止 VAE Decoder 产生幻觉并迫使 3DGS 学习正确的几何，采用双轨损失策略：

**1. 基础重建损失 (LDR 监督)**
直接在截断后的预测图与真实的 LDR 图片之间计算损失：
$$ \mathcal{L}_{recon} = (1 - \lambda) \mathcal{L}_1(I_{pred\_ldr}, I_{gt\_ldr}) + \lambda (1 - \text{SSIM}(I_{pred\_ldr}, I_{gt\_ldr})) $$
*(建议 $\lambda = 0.2$)*

**2. 掩码引导的正规化 (Masked Regularization)**
为了防止 Decoder 在不需要高光的漫反射区域（如阴影或暗部）“乱加”数值，需要引入正规化惩罚：
*   **提取过曝掩码**：从 $I_{gt\_ldr}$ 中提取掩码 $M$。例如，当像素值 $> 0.95$ 时 $M=0$，否则 $M=1$。
*   **惩罚暗部残差**：在 $M=1$（未过曝区域），要求 Decoder 输出的 $I_{specular}$ 尽可能小。
$$ \mathcal{L}_{reg} = \sum (M \odot I_{specular}) $$

**3. 总损失**
$$ \mathcal{L}_{total} = \mathcal{L}_{recon} + \alpha \mathcal{L}_{reg} $$
*(建议 $\alpha = 0.05$)*

---

## 4. 给 Codex 的编程执行步骤指引 (Implementation Prompts)

请在将本框架递交给代码生成模型时，要求其按以下四个阶段输出代码：

1.  **Phase 1: 数据结构与高斯模型**
    *   *指令*：“修改标准 3DGS 的 `GaussianModel` 类，加入 `specular_latents` 参数，完善其在 `create_from_pcd`, `training_setup`, `densify_and_clone` 等几何生长方法中的维度对齐逻辑。”
2.  **Phase 2: 渲染管线 (Render Pipeline)**
    *   *指令*：“重写 `render.py` 中的 `render()` 函数。演示如何将 SH 转换得到的 RGB 与 `specular_latents` 拼接送入 `rasterizer`，并演示如何在光栅化后对输出张量进行通道切分。”
3.  **Phase 3: VAE Decoder 架构**
    *   *指令*：“使用 PyTorch 实现一个名为 `SpecularDecoder` 的轻量级 CNN 模型。输入包含通道数为 $C$ 的特征图和相机视角的 Ray Direction，输出通道数为 3 的高光残差，并确保最终输出通过 Softplus。写明 `forward` 过程。”
4.  **Phase 4: 训练循环与损失计算**
    *   *指令*：“重写 `train.py` 中的主循环逻辑。包含高斯体与 Decoder 的联合正向传播，实现上述定义的 $\mathcal{L}_{recon}$ 和基于阈值掩码的 $\mathcal{L}_{reg}$ 损失，并处理梯度的反向传播。”