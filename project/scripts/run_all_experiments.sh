#!/bin/bash
# 批量实验脚本 - 使用nohup运行所有实验
# 每个实验64个epoch，分布在4个GPU上

cd /home/siton01/md0/crf/tcl

DATA_DIR="dataset/pt_data"
EPOCHS=64
BATCH_SIZE=16
LR="1e-4"
LOG_DIR="project/models/logs"
NOHUP_DIR="project/models/nohup_logs"

mkdir -p $LOG_DIR
mkdir -p $NOHUP_DIR

echo "======================================"
echo "开始批量实验 - $(date)"
echo "======================================"

# 实验列表:
# 1. U-Net + ResNet34 (基准) - GPU 0
# 2. U-Net + ResNet50 - GPU 1
# 3. DeepLabV3+ + ResNet50 (基准) - GPU 2
# 4. DeepLabV3+ + ResNet101 - GPU 3
# 5. MultiScaleFusion + ResNet50 - GPU 0 (排队)
# 6. MultiScaleFusion + ResNet101 - GPU 1 (排队)

echo ""
echo "实验1: U-Net + ResNet34 (基准) on GPU 0"
nohup python project/scripts/train_from_pt.py \
    --data_dir $DATA_DIR \
    --model unet \
    --backbone resnet34 \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --device cuda:0 \
    --experiment unet_resnet34_baseline \
    > $NOHUP_DIR/unet_resnet34.log 2>&1 &
echo "PID: $!"

echo ""
echo "实验2: U-Net + ResNet50 on GPU 1"
nohup python project/scripts/train_from_pt.py \
    --data_dir $DATA_DIR \
    --model unet \
    --backbone resnet50 \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --device cuda:1 \
    --experiment unet_resnet50 \
    > $NOHUP_DIR/unet_resnet50.log 2>&1 &
echo "PID: $!"

echo ""
echo "实验3: DeepLabV3+ + ResNet50 (基准) on GPU 2"
nohup python project/scripts/train_from_pt.py \
    --data_dir $DATA_DIR \
    --model deeplabv3plus \
    --backbone resnet50 \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --device cuda:2 \
    --experiment deeplabv3plus_resnet50_baseline \
    > $NOHUP_DIR/deeplabv3plus_resnet50.log 2>&1 &
echo "PID: $!"

echo ""
echo "实验4: DeepLabV3+ + ResNet101 on GPU 3"
nohup python project/scripts/train_from_pt.py \
    --data_dir $DATA_DIR \
    --model deeplabv3plus \
    --backbone resnet101 \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --device cuda:3 \
    --experiment deeplabv3plus_resnet101 \
    > $NOHUP_DIR/deeplabv3plus_resnet101.log 2>&1 &
echo "PID: $!"

echo ""
echo "======================================"
echo "第一批实验已启动 (4个并行)"
echo "等待30秒后检查状态..."
echo "======================================"

sleep 30

# 检查进程
echo ""
echo "运行中的训练进程:"
ps aux | grep train_from_pt | grep -v grep

echo ""
echo "GPU状态:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv

echo ""
echo "======================================"
echo "日志文件位置: $NOHUP_DIR"
echo "使用以下命令监控:"
echo "  tail -f $NOHUP_DIR/unet_resnet34.log"
echo "  tail -f $NOHUP_DIR/deeplabv3plus_resnet50.log"
echo "======================================"

# 等待第一批完成后启动第二批
echo ""
echo "第二批实验将在第一批完成后自动启动"
echo "MultiScaleFusion实验需要等待GPU空闲"
echo ""

# 创建第二批实验脚本
cat > $NOHUP_DIR/run_batch2.sh << 'EOF'
#!/bin/bash
cd /home/siton01/md0/crf/tcl

DATA_DIR="dataset/pt_data"
EPOCHS=64
BATCH_SIZE=16
LR="1e-4"
NOHUP_DIR="project/models/nohup_logs"

echo "启动第二批实验 - MultiScaleFusion"

echo "实验5: MultiScaleFusion + ResNet50 on GPU 0"
nohup python project/scripts/train_from_pt.py \
    --data_dir $DATA_DIR \
    --model multiscale_fusion \
    --backbone resnet50 \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --device cuda:0 \
    --experiment multiscale_fusion_resnet50 \
    > $NOHUP_DIR/multiscale_fusion_resnet50.log 2>&1 &

echo "实验6: MultiScaleFusion + ResNet101 on GPU 1"
nohup python project/scripts/train_from_pt.py \
    --data_dir $DATA_DIR \
    --model multiscale_fusion \
    --backbone resnet101 \
    --epochs $EPOCHS \
    --batch_size 12 \
    --lr $LR \
    --device cuda:1 \
    --experiment multiscale_fusion_resnet101 \
    > $NOHUP_DIR/multiscale_fusion_resnet101.log 2>&1 &

echo "第二批已启动"
EOF

chmod +x $NOHUP_DIR/run_batch2.sh

echo "第二批脚本已创建: $NOHUP_DIR/run_batch2.sh"
echo "第一批完成后手动运行: bash $NOHUP_DIR/run_batch2.sh"
echo ""
echo "或者直接运行所有6个实验(如果GPU内存充足)..."
