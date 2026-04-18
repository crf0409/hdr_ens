# hdr_ens | HDR 图像集成处理

高动态范围（HDR）图像的多曝光融合与集成学习增强系统。

## 功能特性

- 多曝光 LDR 图像 HDR 合成
- 集成学习融合策略（加权平均 / Stacking）
- 色调映射（Tone Mapping）算法对比
- 图像质量评估（PSNR / SSIM / HDR-VDP）

## 快速开始

```bash
pip install -r requirements.txt

# 处理数据集
cd project/
python preprocess.py --input dataset/

# 运行 HDR 融合
python run_ensemble.py --config config.yaml
```

## 目录结构

```
hdr_ens/
├── project/        # 核心处理代码
├── dataset/        # 多曝光图像数据集
└── SETUP_README.md # 环境配置说明
```
