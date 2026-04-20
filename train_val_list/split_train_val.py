import os
import random

# ==========================================
# 1. 基础配置
# ==========================================
# 你的原始路径
data_dir = '/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/train_npz' 
output_dir = '/data/Student-25/ZhaoXuanJun/kad/train_val_list' 

# 确保输出目录存在
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# ==========================================
# 2. 读取并提取独立的病人 ID
# ==========================================
all_files = os.listdir(data_dir)

# 提取文件名（不带后缀）
slice_names = [f.replace('.npz', '') for f in all_files if f.endswith('.npz')]

# 提取唯一的病人 ID (如 "case0037") 并排序
unique_cases = list(set([name.split('_')[0] for name in slice_names]))
unique_cases.sort()

total_cases_count = len(unique_cases)
print(f"✅ 总共检测到 {len(slice_names)} 张切片。")
print(f"✅ 提取出 {total_cases_count} 个独立的病人 ID。")

# ==========================================
# 3. 按指定人数划分 (Train: 11, Val: 3, Test: 4)
# ==========================================
random.seed(42) 
random.shuffle(unique_cases)

# 确保总数是 18 个，避免索引越界
if len(unique_cases) >= 18:
    # 1. 索引 0 到 11 (不含11)，共 11 个病人
    train_cases = unique_cases[:11]

    # 2. 索引 11 到 14 (不含14)，即 11, 12, 13，共 3 个病人
    val_cases = unique_cases[11:14]

    # 3. 索引 14 之后的所有人，即 14, 15, 16, 17，共 4 个病人
    test_cases = unique_cases[14:]
else:
    # 如果数据不够 18 个，按比例分配（兼容性逻辑）
    print("⚠️ 警告：检测到病人数不足 18，将按比例自动分配。")
    train_end = 11 if len(unique_cases) > 11 else int(len(unique_cases)*0.6)
    val_end = train_end + 3
    train_cases = unique_cases[:train_end]
    val_cases = unique_cases[train_end:val_end]
    test_cases = unique_cases[val_end:]

print(f"📊 划分结果 (按病人数):")
print(f"   - Train: {len(train_cases)} 个病人")
print(f"   - Val:   {len(val_cases)} 个病人")
print(f"   - Test:  {len(test_cases)} 个病人")

# ==========================================
# 4. 将切片名称重新分配到对应的集合中
# ==========================================
train_list = [name for name in slice_names if name.split('_')[0] in train_cases]
val_list = [name for name in slice_names if name.split('_')[0] in val_cases]
test_list = [name for name in slice_names if name.split('_')[0] in test_cases]

# ==========================================
# 5. 写入 txt 文本文件
# ==========================================
def write_list_to_txt(file_list, filename):
    file_list.sort() # 排序保证文件列表整齐
    filepath = os.path.join(output_dir, filename)
    with open(filepath, 'w') as f:
        for item in file_list:
            f.write(f"{item}\n")
    print(f"📄 已生成 {filename} (包含 {len(file_list)} 行切片)")

print("\n开始写入文件...")
write_list_to_txt(train_list, 'train.txt')
write_list_to_txt(val_list, 'val.txt')
write_list_to_txt(test_list, 'test.txt')

print("\n🎉 训练、验证、测试数据划分全部完成！")