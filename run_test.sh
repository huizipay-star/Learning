#!/bin/bash

# === 医学图像分割模型测试脚本 ===
SAVE_RESULTS="no"

# --- 你的正确数据路径 ---
VOLUME_PATH="/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/train_npz"
LIST_DIR="/data/Student-25/ZhaoXuanJun/kad/train_val_list/test"
DATASET="Synapse"
TEST_MODEL="/data/Student-25/ZhaoXuanJun/model/TU_Synapse224/Kadformer_epo50_bs4_lr0.0001_224/last.pth"  #测试用的model路径

export CUDA_VISIBLE_DEVICES=0

# --- 你的模型参数 ---
NUM_CLASSES=4
IMG_SIZE=224
BATCH_SIZE=4
MAX_EPOCHS=300

echo "🧪 开始测试..."
python test.py \
  --volume_path $VOLUME_PATH \
  --dataset $DATASET \
  --num_classes $NUM_CLASSES \
  --list_dir $LIST_DIR \
  --max_epochs $MAX_EPOCHS \
  --batch_size $BATCH_SIZE \
  --img_size $IMG_SIZE \
  --device cuda:0 \
  --test_model $TEST_MODEL 