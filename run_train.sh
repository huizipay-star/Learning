#!/bin/bash

# --- 配置区域（路径100%匹配你的服务器）---
TRAIN_PATH="/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/train_npz"
VAL_PATH="/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/train_npz"
LIST_DIR="/data/Student-25/ZhaoXuanJun/kad/train_val_list"

# 强制指定物理显卡 0 (程序内识别为cuda:0)
export CUDA_VISIBLE_DEVICES=2

# --- 超参数（与代码/需求对齐）---
BATCH_SIZE=4
MAX_EPOCHS=10 #20-100
BASE_LR=0.0001 #1e-4
IMG_SIZE=224
NUM_CLASSES=4
SEED=1234
MAX_ITERATIONS=30000

echo "🚀 启动训练..."
echo "💻 正在使用显卡 0 "

# 执行训练（无任何行内注释，每行末尾仅保留\）
python Synapse_train.py \
    --train_root_path "$TRAIN_PATH" \
    --volume_path "$VAL_PATH" \
    --list_dir "$LIST_DIR" \
    --device "cuda:0" \
    --batch_size "$BATCH_SIZE" \
    --max_epochs "$MAX_EPOCHS" \
    --max_iterations "$MAX_ITERATIONS" \
    --base_lr "$BASE_LR" \
    --img_size "$IMG_SIZE" \
    --num_classes "$NUM_CLASSES" \
    --seed "$SEED" \
    --deterministic 1

echo "✅ 任务完成。"