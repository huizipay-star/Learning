import torch
import torchvision

def log_train_batch_visuals(writer, images, labels, outputs, step, num_classes, show_n=4):
    """
    记录训练过程中的医学图像 Batch 结果到 TensorBoard
    """
    if writer is None:
        return

    with torch.no_grad():
        # 取最多 show_n 个样本来展示，防止图片过长
        show_n = min(show_n, images.shape[0])
        img_show = images[:show_n]
        
        # 增加通道维度 -> [B, 1, H, W]
        label_show = labels[:show_n].unsqueeze(1) 
        pred_show = torch.argmax(outputs[:show_n], dim=1, keepdim=True)

        # 归一化到 0~1 之间以供 TensorBoard 显示
        img_show_norm = (img_show - img_show.min()) / (img_show.max() - img_show.min() + 1e-8)
        label_show_norm = label_show.float() / (num_classes - 1)
        pred_show_norm = pred_show.float() / (num_classes - 1)

        # 拼接图像 (在 Batch 维度拼接：第一行原图，第二行真实标签，第三行预测)
        cat_tensor = torch.cat([img_show_norm, label_show_norm, pred_show_norm], dim=0)
        
        # 转换成网格图，nrow=show_n 保证了一列是一个样本
        img_grid = torchvision.utils.make_grid(cat_tensor, nrow=show_n, normalize=False)
        writer.add_image('Train_Visuals_(Top:Img, Mid:Label, Bot:Pred)', img_grid, step)


def log_test_volume_middle_slice(writer, model, image, label, case_name, step, num_classes, device):
    """
    提取 3D Volume 的中间切片并记录到 TensorBoard
    input;:
        writer = parameters for tensorboard
        model (kadformer)
        image (syn) H x W
        label = Manually annotated images （GT）
        case_name 
        step = The position of the axes in TensorBoard
        num_class = 9 (liver, stomache, colon)
        device = NVIDIA GeForce RTX 4090 D

    """
    #why
    if writer is None:
        return

    # 找到深度方向的中间索引，提取单层切片
    if len(image.shape) == 4:  # 通常为 [1, D, H, W]
        d_idx = image.shape[1] // 2 
        slice_img = image[:, d_idx, :, :].unsqueeze(1).to(device)
        slice_label = label[:, d_idx, :, :].unsqueeze(1).to(device)

    else:  # 如果带有通道维度 [1, 1, D, H, W]
        d_idx = image.shape[2] // 2
        slice_img = image[:, :, d_idx, :, :].to(device)
        slice_label = label[:, d_idx, :, :].unsqueeze(1).to(device)

        
    import torch.nn.functional as F
    target_size = (224, 224)
    input_img = F.interpolate(slice_img, size=target_size, mode='bilinear', align_corners=False)
    with torch.no_grad():
        output = model(input_img) 
        pred_mask = torch.argmax(output, dim=1, keepdim=True)
        # 为了画图对比，把预测出的 mask 缩放回 512x512，这样才能跟原图 label 拼在一起
        pred_mask = F.interpolate(pred_mask.float(), size=(slice_img.shape[2], slice_img.shape[3]), mode='nearest')

    # 2. 归一化与拼接 (保持不变)
    slice_img_norm = (slice_img - slice_img.min()) / (slice_img.max() - slice_img.min() + 1e-8)
    slice_label_norm = slice_label.float() / (num_classes - 1)
    pred_mask_norm = pred_mask.float() / (num_classes - 1)

    cat_tensor = torch.cat([slice_img_norm, slice_label_norm, pred_mask_norm], dim=0)
    img_grid = torchvision.utils.make_grid(cat_tensor, nrow=3, normalize=False)
    
    writer.add_image(f'Test_Predictions/Case_{case_name}_Slice{d_idx}', img_grid, global_step=step)