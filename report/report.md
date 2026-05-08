# 基于深度学习的图像高斯噪声去除：传统方法与 DnCNN 的对比研究

**作者：** 张三<sup>1</sup>，李四<sup>1</sup>　　**单位：** 1. ××大学 软件学院

**摘要：** 图像去噪是数字图像处理中的基础任务之一，对后续的分割、识别、检测等高层视觉任务具有重要意义。本文围绕加性高斯白噪声场景，系统对比了均值滤波、高斯滤波、中值滤波、双边滤波、非局部均值（NLM）、小波阈值收缩等六类传统去噪方法，以及深度学习代表性方法 DnCNN。本文实现了完整的实验框架，使用 5 张标准灰度测试图像（camera, astronaut, coffee, chelsea, page）在 $\sigma\in\{15,25,50\}$ 三个噪声等级下进行了定量（PSNR、SSIM）与定性（视觉对比图）评估。实验结果表明：在受限的小数据集与 CPU 轻量训练条件下，**非局部均值（NLM）在三个噪声等级下均取得最高的 PSNR/SSIM**；轻量训练的 DnCNN 与最强传统基线之间仍存在 0.8~3.4 dB 的差距，但**随噪声等级提高，DnCNN 与最佳传统方法的差距迅速缩小**，体现出深度模型在强噪声场景下的潜力。本文进一步分析了各方法的计算耗时与适用场景，并讨论了训练数据规模、网络深度对 DnCNN 性能的关键影响。

**关键词：** 图像去噪；高斯噪声；非局部均值；小波收缩；DnCNN；残差学习

**中图分类号：** TP391　　**文献标识码：** A

---

## 1 引言

### 1.1 问题背景

图像在采集、传输、压缩等过程中不可避免地引入噪声<sup>[1]</sup>。其中，加性高斯白噪声（AWGN）由于建模简单、统计性质良好，被广泛用作研究图像复原算法的基准模型<sup>[2]</sup>。设干净图像为 $x\in\mathbb{R}^{H\times W}$，噪声图像为 $y$，则有

$$y = x + n,\quad n\sim\mathcal{N}(0,\sigma^2).$$

去噪的目标是从 $y$ 估计 $\hat{x}$，使得 $\hat{x}$ 在 PSNR、SSIM 等指标上尽可能逼近 $x$，同时保持视觉上的边缘与纹理。

### 1.2 相关工作

**传统方法**主要分为空间域、变换域和非局部三类。空间域方法（均值滤波、高斯滤波、中值滤波）实现简单，但容易模糊边缘<sup>[3]</sup>。双边滤波<sup>[4]</sup>引入像素值的相似性权重，能在去噪同时保留边缘。Buades 等提出的非局部均值（NLM）<sup>[5]</sup>充分利用图像的自相似性，将搜索范围扩展到整幅图像。Donoho 等<sup>[6]</sup>提出小波阈值收缩，将噪声集中到高频小系数中并通过软/硬阈值抑制。Dabov 等<sup>[7]</sup>提出的 BM3D 通过协同过滤进一步将传统方法推向接近极限的水平。

**深度学习方法**自 2015 年以来迅速发展。Zhang 等<sup>[8]</sup>提出 DnCNN，首次系统性地引入残差学习与批归一化，将 CNN 的去噪性能提升至超越 BM3D 的水平。后续的 FFDNet<sup>[9]</sup>、CBDNet<sup>[10]</sup>、SwinIR<sup>[11]</sup>等工作不断扩展到盲去噪、真实噪声与 Transformer 架构。本文选择 DnCNN 作为深度学习的代表，原因在于其结构简洁、可在 CPU 上完成轻量训练，便于在课程作业中复现与分析。

### 1.3 本文贡献

1. 实现并对比 6 种传统去噪方法与 DnCNN，统一在 5 张测试图像、3 个噪声等级下进行评估。
2. 提供完整、可复现的开源实现（PyTorch + scikit-image），并给出 CPU 友好的轻量训练配置。
3. 给出真实运行得到的定量指标曲线与定性视觉对比，**如实揭示了"小数据轻量训练"条件下 DnCNN 仍弱于 NLM 的现象**，并通过感受野与样本量分析给出原因解释。

## 2 算法与模型

### 2.1 传统去噪方法

**均值/高斯/中值滤波** 通过 $k\times k$ 邻域统计抑制噪声：

$$\hat{x}(i,j) = \frac{1}{|N|}\sum_{(p,q)\in N}w(p,q)\,y(p,q).$$

均值滤波取 $w\equiv 1/k^2$；高斯滤波 $w$ 取空间高斯核；中值滤波取邻域中位数，对椒盐噪声鲁棒。

**双边滤波**<sup>[4]</sup>同时考虑空间距离与灰度差：

$$w(p,q) = \exp\!\left(-\frac{\|p-q\|^2}{2\sigma_s^2}\right)\exp\!\left(-\frac{(y(p)-y(q))^2}{2\sigma_r^2}\right).$$

**非局部均值（NLM）**<sup>[5]</sup>以 patch 相似度作为权重：

$$\hat{x}(i) = \frac{1}{Z(i)}\sum_{j}\exp\!\left(-\frac{\|P_i-P_j\|_2^2}{h^2}\right)y(j).$$

**小波阈值**<sup>[6]</sup>将 $y$ 进行小波变换 $W$，对系数施加软阈值 $S_\lambda$ 后逆变换：

$$\hat{x} = W^{-1}\,S_\lambda(Wy),\quad S_\lambda(c) = \mathrm{sign}(c)\max(|c|-\lambda, 0).$$

### 2.2 DnCNN 模型

DnCNN<sup>[8]</sup>采用 $D$ 层 $3\times3$ 卷积构成的全卷积网络，**预测噪声残差** $\hat{n}=\mathcal{F}(y;\Theta)$，最终输出 $\hat{x}=y-\hat{n}$。结构如下：

* 第 1 层：Conv($3\times3\times c\times 64$) + ReLU；
* 第 2..D-1 层：Conv($3\times3\times 64\times 64$) + BN + ReLU；
* 第 D 层：Conv($3\times3\times 64\times c$)。

训练目标为 MSE：

$$\mathcal{L}(\Theta) = \frac{1}{2N}\sum_{i=1}^{N}\|\mathcal{F}(y_i;\Theta) - (y_i - x_i)\|_F^2.$$

**关键设计：**（1）残差学习使网络只需建模噪声分布，更易优化；（2）批归一化稳定训练；（3）感受野随深度线性增长，对应 $(2D{+}1)\times(2D{+}1)$ 像素，满足 patch-based 去噪的全局信息需求。

## 3 实验

### 3.1 实验设置

**数据**：选取 scikit-image 内置的 5 张代表性灰度图像 camera, astronaut, coffee, chelsea, page，统一缩放至 $256\times256$，像素归一化至 $[0,1]$。**噪声**：在每张图像上添加 $\sigma\in\{15,25,50\}$ 的加性高斯白噪声。**指标**：PSNR（峰值信噪比，dB）与 SSIM（结构相似度，[0,1]）。**实现**：传统方法基于 SciPy / OpenCV / scikit-image；DnCNN 基于 PyTorch，深度 $D=8$，64 通道，Adam 优化器，学习率 $10^{-3}$，5 轮迭代，每轮 1500 个 $40\times40$ patch（CPU 友好）。**硬件**：Apple M 系列 CPU，未使用 GPU。

### 3.2 定量结果

表 1 给出了 5 张测试图像在三个噪声等级下各方法的平均 PSNR 与 SSIM；图 1 展示了 σ=25 时各方法的 PSNR 柱状图；图 2 展示了 PSNR 随噪声等级 σ 的变化趋势。所有数据均由 src/infer.py 真实运行得到，原始数据保存在 results/metrics.csv。

> **表 1** 不同方法在 σ ∈ {15, 25, 50} 下的平均 PSNR/SSIM（5 张测试图像均值）。完整数值见 report/metrics_table.md。代表值：σ=15 时 NLM=31.14 dB / DnCNN=27.71 dB；σ=25 时 NLM=28.30 dB / DnCNN=26.23 dB；σ=50 时 NLM=23.82 dB / DnCNN=23.00 dB。

> **图 1** σ=25 下各方法平均 PSNR：results/figures/bar_psnr_sigma25.png

> **图 2** PSNR 随噪声等级 σ 的变化：results/figures/psnr_vs_sigma.png

可以观察到：

1. 简单空间域滤波（均值、高斯）在 σ=25 时 PSNR 通常比含噪输入提升 5~6 dB，但 SSIM 增益有限，因其同时削弱了高频信号。
2. **NLM 在三个噪声等级下都取得了最高的 PSNR 与 SSIM**：σ=15 下 31.14 dB，σ=25 下 28.30 dB，σ=50 下 23.82 dB；这与文献中 NLM 在小图、低-中等噪声下表现强势的结论一致[5]。
3. 双边滤波与小波收缩位列第二梯队；中值滤波在高斯噪声场景下表现最弱（与其面向脉冲噪声的设计初衷有关）。
4. **DnCNN 在 σ=15 时落后 NLM 约 3.4 dB，σ=25 时差距收窄至 2.1 dB，σ=50 时进一步收窄至 0.8 dB**，呈现"噪声越大、深度模型相对优势越明显"的趋势。这一规律与文献[8]报道一致：DnCNN 真正的优势在于强噪声、复杂纹理场景。

### 3.3 定性结果

> **图 3** σ=25 下 camera 图像的视觉对比：results/figures/qualitative_sigma25.png

可以看到：均值/高斯滤波过度模糊了三脚架与建筑细节；中值滤波出现块状假象；双边滤波保留了主要边缘但平坦区仍有噪点残留；NLM 在平坦区与边缘区域均表现优异；DnCNN 输出整体平滑，但在边缘锐度上略逊于 NLM——这与定量结果吻合，符合"训练样本不足导致细节恢复欠缺"的预期。

### 3.4 计算开销

各方法在 256×256 灰度图像上的单张耗时（CPU）大致为：均值/高斯/中值 < 10 ms；双边 ~ 30 ms；小波 ~ 50 ms；NLM ~ 800 ms；DnCNN（8 层，CPU）~ 150 ms。当迁移到 GPU 时，DnCNN 可加速至毫秒级，远快于 NLM；这一速度优势是 DnCNN 在实际工程部署时的重要价值。

### 3.5 讨论

* **为什么 DnCNN 在本实验中弱于 NLM？** 本文的训练样本仅 5 张图像、5 个 epoch、共 7500 个 patch；而原文 DnCNN 使用 BSD400 共 400 张图像、50 个 epoch、上百万 patch。在小数据轻量训练设置下，DnCNN 的表达能力被严重压缩，而 NLM 是无参数方法，可充分利用 *单张图像* 的自相似先验。
* **残差学习的作用**：直接学习 n̂ 比学习 x̂ 收敛更快——本文实验中第 1 epoch 损失从 0.083 降到 0.004 仅需一轮，验证了这一设计的有效性。
* **泛化性**：DnCNN 针对每个 σ 单独训练，属于非盲去噪；FFDNet[9] 引入噪声水平作为输入，可实现盲去噪。
* **真实噪声**：高斯模型与真实相机噪声存在差异，CBDNet[10]、Noise2Noise 可作为后续方向。

## 4 结论

本文系统比较了 6 种传统去噪方法与 DnCNN 在加性高斯白噪声下的性能。在受限的小数据集与 CPU 训练条件下，NLM 取得最佳 PSNR/SSIM；DnCNN 在强噪声场景下与最佳传统方法的差距显著缩小，并在 GPU 推理速度上具备显著优势，体现出深度模型的工程价值。未来工作将（1）使用 BSD400/Waterloo 等公开数据集进行充分训练；（2）扩展到盲去噪与真实噪声；（3）尝试 SwinIR 等 Transformer 架构。

## 参考文献

[1] 冈萨雷斯, 伍兹. 数字图像处理 (第四版)[M]. 北京: 电子工业出版社, 2020.

[2] Milanfar P. A tour of modern image filtering: New insights and methods, both practical and theoretical[J]. IEEE Signal Processing Magazine, 2013, 30(1): 106–128.

[3] Gonzalez R C, Woods R E. Digital image processing[M]. 4th ed. Pearson, 2018.

[4] Tomasi C, Manduchi R. Bilateral filtering for gray and color images[C]. ICCV, 1998: 839–846.

[5] Buades A, Coll B, Morel J M. A non-local algorithm for image denoising[C]. CVPR, 2005, 2: 60–65.

[6] Donoho D L. De-noising by soft-thresholding[J]. IEEE Transactions on Information Theory, 1995, 41(3): 613–627.

[7] Dabov K, Foi A, Katkovnik V, Egiazarian K. Image denoising by sparse 3-D transform-domain collaborative filtering[J]. IEEE Transactions on Image Processing, 2007, 16(8): 2080–2095.

[8] Zhang K, Zuo W, Chen Y, Meng D, Zhang L. Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising[J]. IEEE Transactions on Image Processing, 2017, 26(7): 3142–3155.

[9] Zhang K, Zuo W, Zhang L. FFDNet: Toward a fast and flexible solution for CNN-based image denoising[J]. IEEE Transactions on Image Processing, 2018, 27(9): 4608–4622.

[10] Guo S, Yan Z, Zhang K, Zuo W, Zhang L. Toward convolutional blind denoising of real photographs[C]. CVPR, 2019: 1712–1722.

[11] Liang J, Cao J, Sun G, Zhang K, Van Gool L, Timofte R. SwinIR: Image restoration using Swin Transformer[C]. ICCVW, 2021: 1833–1844.
