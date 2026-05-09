# 图像去噪：传统方法与深度学习（DnCNN）的对比研究

> 数字图像处理课程大作业（2人合作）
> 主题：高斯噪声下，对比经典空间域 / 变换域去噪与深度学习方法 DnCNN 的效果。

## 1. 目录结构

```
PictureProcessing/
├── README.md
├── environment.yml          # conda 环境（含 PyTorch CPU + skimage + opencv 等）
├── requirements.txt         # 等价的 pip 依赖
├── scripts/
│   ├── setup_env.sh         # 一键创建 conda 环境
│   ├── run_demo.sh          # 运行完整对比实验
│   └── make_report.py       # 生成 .docx 与 .pdf 报告
├── src/
│   ├── utils.py             # 噪声添加、图像 IO、补丁切分
│   ├── metrics.py           # PSNR / SSIM
│   ├── traditional.py       # 均值、高斯、中值、双边、NLM、Wavelet
│   ├── dncnn.py             # DnCNN 网络结构
│   ├── train.py             # DnCNN 轻量训练（CPU 可跑）
│   ├── infer.py             # 主流程：加噪 → 各方法去噪 → 指标 → 出图
│   └── visualize.py         # 折线/柱状/对比拼图
├── data/                    # 自动从 skimage 抓取 camera/astronaut/coffee 等
├── results/
│   ├── figures/             # 论文用图
│   └── metrics.csv          # 量化结果
├── report/
│   ├── report.md            # 报告 Markdown 源
│   ├── report.docx          # 软件学报近似排版（运行 make_report.py 生成）
│   └── report.pdf           # 同上
└── ppt/
    └── slides.md            # Marp 兼容；可一键导出 pptx
```

## 2. 环境准备（CPU 即可）

**方式一：推荐 — conda + pip（已验证）**

```bash
# 1. 创建 conda 环境并安装科学计算包
conda create -n imgproc python=3.10 numpy scipy scikit-image matplotlib pillow pywavelets pandas tqdm opencv -c conda-forge -y

# 2. 激活并安装 PyTorch + 文档工具
conda activate imgproc
pip install torch torchvision python-docx reportlab

# 3. macOS 用户：解决 OpenMP 冲突（仅需执行一次）
conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE -n imgproc
conda deactivate && conda activate imgproc
```

**方式二：精确复现（锁定版本）**

```bash
conda env create -f environment-lock.yml -n imgproc
conda activate imgproc
```

**方式三：纯 pip（venv）**

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macOS 需设置: export KMP_DUPLICATE_LIB_OK=TRUE
```

## 3. 运行

```bash
# (可选) 训练一个轻量 DnCNN（CPU 约 5~15 分钟，默认 5 epoch）
python -m src.train --epochs 5 --sigma 25

# 运行完整对比，输出指标表与图
python -m src.infer --sigma 25
```

结果将写入 `results/`，论文图片直接引用。

## 4. 生成报告与 PPT

```bash
python scripts/make_report.py     # 生成 report/report.docx / .pdf
# PPT 用 Marp 导出（VS Code 装 Marp for VS Code 插件，或：）
npx @marp-team/marp-cli ppt/slides.md -o ppt/slides.pptx
```

> 软件学报正式排版：将 `report.docx` 的文字粘贴到官网模板（首页 → 作者园地 →
> 排版样例2025年版），即可获得官方样式。

## 5. 分工说明

| 成员 | 学号 | 主要工作 |
| ---- | ---- | -------- |
| 代表人（占位） | 25214601 | 算法实现（DnCNN、训练/推理）、实验与可视化、报告 3-5 节 |
| 合作者（占位） | 25214602 | 传统方法实现、文献调研、报告 1-2 节、PPT 制作 |

## 6. 数据与版权

实验仅使用 `skimage.data` 的公共测试图（camera, astronaut, coffee, chelsea, page）。
代码原创，参考资料见报告参考文献。
