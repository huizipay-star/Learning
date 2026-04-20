import logging
import os
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils import DiceLoss, test_single_volume, calculate_metric_percase, val_single_volume
from torchvision import transforms
from utils import CosineAnnealingWarmRestarts
from dataset.dataset_synapse import Synapse_dataset, RandomGenerator
from visualizer import log_train_batch_visuals


class FocalLoss(nn.Module):#定义Focal Loss类
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 计算交叉熵
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # pt 是预测概率
        
        # 计算 Focal Loss 公式: FL = alpha * (1 - pt)^gamma * CE
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
    '''
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        """
        alpha: 可以是标量，也可以是列表/张量（对应每个类别的权重）
        """
        super(FocalLoss, self).__init__()
        # 如果传入的是列表，先转为 tensor
        if isinstance(alpha, (list, np.ndarray)):
            self.alpha = torch.tensor(alpha)
        else:
            self.alpha = alpha
            
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 1. 计算标准的交叉熵（不进行 reduction，保留每个像素的 loss）
        # 注意：这里不能在 F.cross_entropy 里直接传 weight，
        # 因为 Focal Loss 的权重是作用在整体公式上的
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # 2. 计算 pt (预测概率)
        pt = torch.exp(-ce_loss)
        
        # 3. 处理 alpha 权重
        if self.alpha is not None:
            # 确保 alpha 在正确的设备上
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            
            # 根据 targets 的类别索引，为每个像素分配对应的 alpha 权重
            # targets 形状是 [B, H, W]，通过索引后得到同样形状的权重矩阵
            at = self.alpha[targets.data.view(-1)].view_as(targets)
            focal_loss = at * (1 - pt) ** self.gamma * ce_loss
        else:
            focal_loss = (1 - pt) ** self.gamma * ce_loss

        # 4. 聚合结果
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
    '''
def trainer_datasets(args, model, snapshot_path):
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu

    db_train = Synapse_dataset(base_dir=args.train_root_path, 
                               list_dir=args.list_dir, 
                               split="train", # 对应 train.txt
                               transform=transforms.Compose([
                                   # 确保传入 split='train' 开启transform数据增强
                                   RandomGenerator(output_size=[args.img_size, args.img_size], split='train')
                               ]))

    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    
    # 初始化最好成绩为 0 (Dice 越高越好)
    best_performance = 0.0 
    
    model.train()
    ce_loss = FocalLoss(gamma=2)
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01)
    lr_ = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1, eta_min=1e-4)
    writer = SummaryWriter(snapshot_path + '/log')
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    
    with tqdm(total = max_epoch, ncols=70, leave = False) as iterator:
        for epoch_num in range(max_epoch):
            epoch_loss = 0.0
            
            # ================== Training Process ==================
            with tqdm(total = len(trainloader), desc="epoch {}".format(epoch_num), leave = False) as t:
                for i_batch, sampled_batch in enumerate(trainloader):
                    image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
                    image_batch, label_batch = image_batch.to(args.device), label_batch.to(args.device)
                    
                    outputs = model(image_batch).to(args.device)
                    
                    # loss functions
                    loss_ce = ce_loss(outputs, label_batch[:].long())
                    loss_dice = dice_loss(outputs, label_batch, softmax=True)
                    loss = 0.5 * loss_ce + 0.5 * loss_dice

                    # back prop
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    # use scedular if you need learning rate decay
                    lr_.step(epoch_num + i_batch / len(trainloader))
                    epoch_loss += loss.item()
                    iter_num = epoch_num * len(trainloader) + i_batch
                    
                    # 1. 记录 Loss 和 LR 到 TensorBoard
                    writer.add_scalar('Train/Total_Loss', loss.item(), iter_num)
                    writer.add_scalar('Train/Loss_CE', loss_ce.item(), iter_num)
                    writer.add_scalar('Train/Loss_Dice', loss_dice.item(), iter_num)
                    writer.add_scalar('Train/Learning_Rate', optimizer.param_groups[0]['lr'], iter_num)

                    # 2. 每 50 个 batch 画一次图
                    if i_batch % 50 == 0:
                        log_train_batch_visuals(
                            writer=writer, 
                            images=image_batch, 
                            labels=label_batch, 
                            outputs=outputs, 
                            step=iter_num, 
                            num_classes=args.num_classes
                        )
                    
                    # update progress bar
                    t.set_postfix(loss = loss.item(), loss_ce = loss_ce.item(), loss_dice = loss_dice.item())
                    t.update()

            # ================== Validation Process ==================
            logging.info("Start validation for epoch {}".format(epoch_num))
            
            # 直接调用上面写好的 inference 函数
            # performance 通常是 mean_dice，越高越好
            performance = inference(args, model, best_performance)
            
            # 将验证集的表现记录进 TensorBoard
            writer.add_scalar('Val/Mean_Dice', performance, epoch_num)

            # 判断模型是否在验证集上取得了历史最好成绩
            if performance > best_performance:
                best_performance = performance
                save_mode_path = os.path.join(snapshot_path, 'best.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info(f"Model saved! New best mean_dice: {best_performance:.4f}")
            
            # 切回训练模式 (非常重要！因为 inference 函数里调用了 model.eval())
            model.train()
            # ========================================================

            avg_loss = epoch_loss / len(trainloader)
            current_lr = optimizer.param_groups[0]['lr']
            logging.info('Epoch [%d/%d] - Avg Loss: %.4f - LR: %.6f' % (epoch_num, max_epoch, avg_loss, current_lr))
            
            iterator.set_postfix(learning_rate = optimizer.param_groups[0]['lr'])

            save_mode_path = os.path.join(snapshot_path, 'last.pth')
            torch.save(model.state_dict(), save_mode_path)

            save_interval = 2

            if (epoch_num + 1) % save_interval == 0:
                save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)

            if epoch_num >= max_epoch - 1:
                save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                iterator.close()
                break

    writer.close()
    return "Training Finished!"

def inference(args, model, best_performance, writer=None, epoch=0):
    db_val = Synapse_dataset(base_dir=args.volume_path, 
                             list_dir=args.list_dir, 
                             split="val",
                             transform=transforms.Compose([
                                 RandomGenerator(output_size=[args.img_size, args.img_size], split='val')
                             ]))
    testloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    
    model.eval()
    total_metric = 0.0 # 修改变量名防止混淆
    
    with torch.no_grad():
        for i_batch, sampled_batch in tqdm(enumerate(testloader)):
            image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
            image, label = image.to(args.device), label.to(args.device)
            
            # 推理
            metric_i = val_single_volume(image, label, model, classes=args.num_classes,
                                         patch_size=[args.img_size, args.img_size],
                                         case=case_name, device=args.device)
            total_metric += np.array(metric_i)

            # --- 新增：每个 Epoch 记录验证集的第一张图到 TensorBoard ---
            if i_batch == 0 and writer is not None:
                # 重新过一遍模型拿到 outputs 供画图
                outputs = model(image)
                log_train_batch_visuals(
                    writer=writer, 
                    images=image, 
                    labels=label, 
                    outputs=outputs, 
                    step=epoch, 
                    num_classes=args.num_classes,
                    show_n=1 # 验证集通常只看一张典型图
                )
                # 修改一下 tag 防止跟训练图混淆
                # 你可以去 visualizer.py 改名，或者直接在这里手动 writer.add_image

    # 循环结束后再计算平均值
    metric_list = total_metric / len(testloader)
    performance = np.mean(metric_list, axis=0) # 如果是多指标，取 Dice 的平均
    
    logging.info('Testing performance in val model: mean_dice : %f, best_dice : %f' % (performance, best_performance))
    return performance


'''
def trainer_datasets(args, model, snapshot_path):
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu

    db_train = Synapse_dataset(base_dir=args.train_root_path, list_dir=args.list_dir, split="train",
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))

    print("The length of train set is: {}".format(len(db_train))) #db_train修改

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = FocalLoss(gamma=2)
    dice_loss = DiceLoss(num_classes)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01) #WD = 1e-4
    lr_ = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1, eta_min=1e-4)
    writer = SummaryWriter(snapshot_path + '/log')
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    
    with tqdm(total = max_epoch, ncols=70, leave = False) as iterator:
        for epoch_num in range(max_epoch): #20 epoch
            epoch_loss = 0.0
            #training process

            #take one training cycle
            with tqdm(total = len(trainloader), desc="epoch {}".format(epoch_num), leave = False) as t:
                for i_batch, sampled_batch in enumerate(trainloader):
                    image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
                    image_batch, label_batch = image_batch.to(args.device), label_batch.to(args.device)
                    #print(label_batch.shape)
                    outputs = model(image_batch).to(args.device)
                    
                    #loss functions
                    loss_ce = ce_loss(outputs, label_batch[:].long()) #Focal loss
                    loss_dice = dice_loss(outputs, label_batch, softmax=True)
                    loss = 0.5 * loss_ce + 0.5 * loss_dice

                    # back prop
                    optimizer.zero_grad()
                    loss.backward()
                    # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪：在反向传播过程中限制梯度的大小
                    optimizer.step()

                    # use scedular if you need learning rate decay
                    #current_step = epoch_num * len(trainloader) + i_batch
                    lr_.step(epoch_num + i_batch / len(trainloader))
                    #metric_list += np.array(metric_i)
                    epoch_loss += loss.item()
                    iter_num = epoch_num * len(trainloader) + i_batch
                    
                    # 1. 记录 Loss 和 LR 到 TensorBoard
                    writer.add_scalar('Train/Total_Loss', loss.item(), iter_num)
                    writer.add_scalar('Train/Loss_CE', loss_ce.item(), iter_num)
                    writer.add_scalar('Train/Loss_Dice', loss_dice.item(), iter_num)
                    writer.add_scalar('Train/Learning_Rate', optimizer.param_groups[0]['lr'], iter_num)

                    # 2. 每 50 个 batch 画一次图
                    if i_batch % 50 == 0:
                        log_train_batch_visuals(
                            writer=writer, 
                            images=image_batch, 
                            labels=label_batch, 
                            outputs=outputs, 
                            step=iter_num, 
                            num_classes=args.num_classes  # 确保传入正确的类别数
                        )
                    #writer.add_scalar('info/lr', lr_, iter_num)
                    #update progress bar
                    t.set_postfix(loss = loss.item(), loss_ce = loss_ce.item(), loss_dice = loss_dice.item())
                    t.update()

            #now we need to validate the model on validation set
            with tqdm(fffffffffff
                      



            #is the loss best on validation
            if yes:
                save the model
                save_mode_path = os.path.join(snapshot_path, 'best.pth')
                torch.save(model.state_dict(), save_mode_path)
            else
                continue
            avg_loss = epoch_loss / len(trainloader)
            current_lr = optimizer.param_groups[0]['lr']
            logging.info('Epoch [%d/%d] - Avg Loss: %.4f - LR: %.6f' % (epoch_num, max_epoch, avg_loss, current_lr))
            #print("第%d个epoch的学习率：%f" % (epoch_num, optimizer.param_groups[0]['lr']))
            iterator.set_postfix(learning_rate = optimizer.param_groups[0]['lr'])
            # lr_list.append(optimizer.param_groups[0]['lr'])
            #lr_.step() #让学习率随着每个iteration变化，而不是每一个 epoch 变化
            # print("loss_all:", float(loss_all))

            #writer.add_scalar('info/total_loss', loss_all/num, epoch_num)

            save_mode_path = os.path.join(snapshot_path, 'last.pth')
            torch.save(model.state_dict(), save_mode_path)

            save_interval = 2

            if (epoch_num + 1) % save_interval == 0:
                save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                #logging.info("save model to {}".format(save_mode_path))

            if epoch_num >= max_epoch - 1:
                save_mode_path = os.path.join(snapshot_path, 'epoch_' + str(epoch_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                #logging.info("save model to {}".format(save_mode_path))
                iterator.close()
                break

    writer.close()
    return "Training Finished!"
    '''