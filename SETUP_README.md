# 遥感影像语义分割实验 - 开荒文档

## 项目概述
不透水面提取（Impervious Surface Extraction）语义分割项目，基于多种深度学习模型进行遥感影像分割。

## 目录结构
```
hdr_ens/
├── dataset/
│   └── pt_data/           # 预处理好的.pt格式数据（3.7GB）
│       ├── batch_0000.pt  # 数据分批文件
│       ├── batch_0001.pt
│       ├── batch_0002.pt
│       ├── batch_0003.pt
│       ├── batch_0004.pt
│       ├── metadata.json  # 数据集元信息
│       └── splits.json    # 训练/验证集划分
├── project/
│   ├── models/            # 模型定义
│   │   ├── segmentation_models.py  # 所有分割模型
│   │   ├── checkpoints/   # 模型权重保存目录
│   │   └── nohup_logs/    # 训练日志
│   ├── scripts/           # 训练脚本
│   │   ├── train_from_pt.py        # 主训练脚本
│   │   └── run_experiments_parallel.py  # 批量实验脚本
│   └── toolbox/           # 工具函数
└── SETUP_README.md        # 本文档
```

## 环境配置

### 1. 创建conda环境
```bash
conda create -n seg python=3.10 -y
conda activate seg
```

### 2. 安装依赖
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas tqdm scikit-learn
pip install timm  # 用于预训练backbone
```

### 3. 验证GPU
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"
```

## 数据说明

### 数据格式
- **输入**: 4波段遥感影像 (B, G, R, NIR)，256x256 patches
- **标签**: 二分类 (0: 透水面, 1: 不透水面)
- **像素值范围**: 0-15000（已在训练时归一化为 /10000.0）

### 数据加载
数据已预处理为.pt格式，包含：
- `images`: torch.Tensor, shape [N, 4, 256, 256]
- `masks`: torch.Tensor, shape [N, 256, 256]

## 支持的模型

| 模型 | 支持的Backbone | 说明 |
|------|----------------|------|
| unet | resnet34/50/101 | 经典U-Net |
| deeplabv3plus | resnet50/101 | DeepLabV3+ |
| fcn | resnet50/101 | 全卷积网络 |
| pspnet | resnet50/101 | 金字塔池化网络 |
| segnet | resnet34 | 编码器-解码器 |
| hrnet | resnet50 | 高分辨率网络 |
| efficientunet | resnet50 | 高效U-Net |
| multiscale_fusion | resnet50/101 | 多尺度融合网络 |

## 快速开始

### 单模型训练
```bash
cd /home/siton02/md0/crf/hdr_ens

# 训练 U-Net
python project/scripts/train_from_pt.py \
    --data_dir dataset/pt_data \
    --model unet \
    --backbone resnet50 \
    --epochs 16 \
    --batch_size 24 \
    --lr 1e-4 \
    --device cuda:0 \
    --experiment unet_resnet50
```

### 批量实验
```bash
# 修改 run_experiments_parallel.py 中的实验配置后运行
nohup python project/scripts/run_experiments_parallel.py > run_experiments.log 2>&1 &
```

### 监控训练
```bash
# 查看GPU使用
nvidia-smi

# 查看训练日志
tail -f project/models/nohup_logs/unet_resnet50.log

# 查看当前epoch
grep "Epoch" project/models/nohup_logs/unet_resnet50.log | tail -5
```

## 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| --data_dir | 必填 | .pt数据目录 |
| --model | unet | 模型类型 |
| --backbone | resnet50 | 骨干网络 |
| --epochs | 64 | 训练轮数 |
| --batch_size | 16 | 批次大小 |
| --lr | 1e-4 | 学习率 |
| --device | cuda:0 | GPU设备 |
| --experiment | 必填 | 实验名称 |
| --preload | False | 是否预加载数据到内存 |

## 加速技巧

### 1. RAM缓存数据
```bash
# 复制数据到内存
cp -r dataset/pt_data /dev/shm/pt_data

# 使用内存路径训练
python project/scripts/train_from_pt.py --data_dir /dev/shm/pt_data ...
```

### 2. 增大batch_size
根据GPU显存调整：
- 24GB显存: batch_size=24-32
- 12GB显存: batch_size=12-16

### 3. 多GPU并行
修改 `run_experiments_parallel.py` 中的 `AVAILABLE_GPUS` 列表

## 当前Baseline结果 (Epoch 7/16)

| 模型 | Backbone | mIoU | OA |
|------|----------|------|-----|
| multiscale_fusion | resnet50 | 0.1749 | 82.1% |
| pspnet | resnet50 | 0.1721 | 82.9% |
| multiscale_fusion | resnet101 | 0.1693 | 81.3% |
| fcn | resnet50 | 0.1690 | - |

## 改进方向建议

1. **数据增强**: 添加随机翻转、旋转、颜色抖动
2. **损失函数**: 尝试 Dice Loss, Focal Loss, 或组合损失
3. **学习率调度**: 使用 CosineAnnealingLR 或 ReduceLROnPlateau
4. **模型改进**: 添加注意力机制 (CBAM, SE)
5. **后处理**: CRF, 形态学操作

## 输出文件

- **模型权重**: `project/models/checkpoints/{experiment}_best.pth`
- **训练日志**: `project/models/nohup_logs/{experiment}.log`

## 常见问题

### Q: Loss变成NaN
A: 检查数据归一化，代码中已添加 `image.float() / 10000.0`

### Q: GPU利用率低
A: 数据加载瓶颈，使用RAM缓存或增加num_workers

### Q: 显存不足
A: 减小batch_size，或使用更小的backbone (resnet34)

## 联系方式
如有问题请联系原始开发者。
