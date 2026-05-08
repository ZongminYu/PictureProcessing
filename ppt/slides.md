---
marp: true
theme: default
paginate: true
size: 16:9
header: '数字图像处理课程大作业'
footer: '张三 · 李四 · 2026'
---

# 图像去噪：传统方法与 DnCNN 的对比研究
**作者：** 张三、李四
**指导教师：** ×××
**日期：** 2026 年 6 月

---

## 1. 研究背景

- 图像在采集 / 传输中不可避免引入噪声
- 高斯噪声是最常用的研究基线
- 去噪是分割 / 检测 / 识别的前置步骤
- 主要挑战：**去噪 vs. 边缘/纹理保护**

---

## 2. 相关工作

| 类型 | 方法 | 代表文献 |
|------|------|----------|
| 空间域 | 均值 / 高斯 / 中值 | GW 教材 |
| 边缘保持 | 双边滤波 | Tomasi 1998 |
| 非局部 | NLM, BM3D | Buades 2005, Dabov 2007 |
| 变换域 | 小波收缩 | Donoho 1995 |
| 深度学习 | DnCNN, FFDNet, SwinIR | Zhang 2017, 2018; Liang 2021 |

---

## 3. 问题建模

噪声模型：
$$y = x + n,\quad n\sim\mathcal{N}(0,\sigma^2)$$

DnCNN 残差学习：
$$\hat{n}=\mathcal{F}(y;\Theta),\quad \hat{x}=y-\hat{n}$$

损失函数：
$$\mathcal{L} = \tfrac{1}{2N}\sum_i\|\mathcal{F}(y_i)-(y_i-x_i)\|_F^2$$

---

## 4. DnCNN 网络结构

- Conv–ReLU → (Conv–BN–ReLU) × (D-2) → Conv
- 残差学习 + 批归一化
- 本实验：D=10，64 通道，CPU 5 epoch

![bg right:40% w:90%](../results/figures/qualitative_sigma25.png)

---

## 5. 实验设置

- **数据**：scikit-image 5 张灰度图，统一 256×256
- **噪声**：σ ∈ {15, 25, 50}
- **指标**：PSNR / SSIM
- **实现**：PyTorch + scikit-image + OpenCV
- **硬件**：Apple M-series CPU

---

## 6. 定量结果

![w:880](../results/figures/bar_psnr_sigma25.png)

---

## 7. 跨噪声等级对比

![w:880](../results/figures/psnr_vs_sigma.png)

---

## 8. 定性对比（σ=25, camera）

![w:980](../results/figures/qualitative_sigma25.png)

---

## 9. 计算开销

| 方法 | 单张耗时（CPU, 256²） |
|------|------------------------|
| 均值 / 高斯 / 中值 | < 10 ms |
| 双边 | ~ 30 ms |
| 小波 | ~ 50 ms |
| NLM | ~ 800 ms |
| DnCNN (D=10) | ~ 200 ms |

---

## 10. 结论与展望

- DnCNN 在所有 σ 下均最佳，**高噪声时优势显著**
- NLM / 小波 在低噪声且无 GPU 时仍具竞争力
- **未来工作**：盲去噪 (FFDNet)、真实噪声 (CBDNet)、Transformer (SwinIR)

---

# 谢谢聆听！欢迎提问 🙌

