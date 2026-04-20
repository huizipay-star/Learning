import argparse
import logging
import os
import random
import sys
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import tester
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset.dataset_synapse import Synapse_dataset
from utils import test_single_volume
from visualizer import log_test_volume_middle_slice
# from networks.unet import UNet
from networks.kadformer import Kadformer
from tensorboardX import SummaryWriter

parser = argparse.ArgumentParser()
parser.add_argument('--volume_path', type=str,
                    default='/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/train_npz', help='root dir for validation volume data')  #run_test.sh传参
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--num_classes', type=int,
                    default=4, help='output channel of network')
parser.add_argument('--list_dir', type=str,
                    default='/data/Student-25/ZhaoXuanJun/kad/train_val_list/test', help='list dir')

parser.add_argument('--max_iterations', type=int,default=14000, help='maximum epoch number to train')#30000改为14000
parser.add_argument('--max_epochs', type=int, default=300, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=8, help='batch_size per gpu')
parser.add_argument('--img_size', type=int, default=224, help='input patch size of network input')
parser.add_argument('--is_savenii', default=True, action="store_true", help='whether to save results during inference')

parser.add_argument('--n_skip', type=int, default=3, help='using number of skip-connect, default is num')

parser.add_argument('--test_save_dir', type=str, default='./predictions', help='saving prediction as nii!')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.001, help='segmentation network learning rate')
parser.add_argument('--seed', type=int, default=1234, help='random seed')
parser.add_argument('--device', type=str, default='cuda:0', help='gpu device')
parser.add_argument('--test_model', type=str,
                    default='/data/Student-25/ZhaoXuanJun/model/TU_Synapse224/Kadformer_epo50_bs4_lr0.0001_224/last.pth',help='path for model')
args = parser.parse_args()


def inference(args, model, test_save_path=None,writer=None):
    db_test = args.Dataset(base_dir=args.volume_path, split="test", list_dir=args.list_dir, transform = None)
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    model.eval()
    # metric_list = np.zeros(5)  # 初始化一个包含5个元素的浮点数组
    metric_list = 0.0
    all_nii_dict = {}
    count_dict = {}
    count = 0
    valid_slice_count = 0

    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        h, w = sampled_batch["image"].size()[2:]
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        print(image.shape, label.shape)
        '''
        output = model(image.to(args.device))
        metric_i = tester.calculate_segmentation_metrics(output.cpu(), label, num_classes=args.num_classes)
        '''
        #metric_i是结果矩阵，存储了模型对当前这一个病例（Case）在各个类别上表现的评估得分
        metric_i = test_single_volume(image, label, model, classes=args.num_classes,
                                      patch_size=[args.img_size, args.img_size],
                                      test_save_path=test_save_path, case=case_name, z_spacing=args.z_spacing,
                                      device=args.device)
        ''' 
        #注释掉 3D 中间切片的可视化函数，防止 2D 图像报错（2D图像没有Z轴）
        log_test_volume_middle_slice(
            writer=writer,
            model=model,
            image=image,
            label=label,
            case_name=case_name,
            step=i_batch,
            num_classes=args.num_classes,
            device=args.device
        )
        '''
        #metric_list += np.array(metric_i)
        metric_i_arr = np.array(metric_i)
        #剔除掉NAN和INF后的为有效切片，valid_slice_count = i++
        if np.isnan(metric_i_arr).any() or np.isinf(metric_i_arr).any():
            logging.info(f"Skip slice {case_name} due to NaN/Inf in metrics (likely empty foreground).")
            continue
        metric_list += metric_i_arr
        valid_slice_count += 1
        #计算当前切片的mean_dice和mean_hd95
        logging.info('idx %d case %s mean_dice %f mean_hd95 %f' % (i_batch, case_name, np.mean(metric_i_arr, axis=0)[0], np.mean(metric_i_arr, axis=0)[1]))
    #计算mean的时候除以有效切片数valid_slice_count
    if valid_slice_count > 0:
        metric_list = metric_list / valid_slice_count
    else:
        logging.warning("No valid slices found for metric calculation!")

    for i in range(1, args.num_classes):
        logging.info('Mean class %d mean_dice %f mean_hd95 %f' % (i, metric_list[i - 1][0], metric_list[i - 1][1]))
    performance = np.mean(metric_list, axis=0)[0]
    mean_hd95 = np.mean(metric_list, axis=0)[1]
    logging.info('Testing performance in best val model: mean_dice : %f mean_hd95 : %f' % (performance, mean_hd95))
    return "Testing Finished!"


if __name__ == "__main__":

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_config = {
        'Synapse': {
            'Dataset': Synapse_dataset,
            'volume_path': '/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/train_npz',
            'list_dir': '/data/Student-25/ZhaoXuanJun/kad/Synapse_list',
            'num_classes': 4,
            'z_spacing': 1,
        },
    }
    dataset_name = args.dataset
    args.num_classes = dataset_config[dataset_name]['num_classes']
    #args.volume_path = dataset_config[dataset_name]['volume_path'] #防止dataset_config覆盖sh文件的传参
    args.Dataset = dataset_config[dataset_name]['Dataset']
    args.list_dir = dataset_config[dataset_name]['list_dir']
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    args.is_pretrain = False

    net = Kadformer(num_classes=args.num_classes).to(args.device)

    # name the same snapshot defined in train script!
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "../model/{}/{}".format(args.exp, net.__class__.__name__)
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    snapshot_path = snapshot_path + '_epo' + str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    snapshot_path = snapshot_path + '_' + str(args.max_iterations)[0:2] + 'k' if args.max_iterations != 30000 else snapshot_path
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed!=1234 else snapshot_path


    snapshot = os.path.join(snapshot_path, 'last.pth')
    snapshot = args.test_model
    if not os.path.exists(snapshot): snapshot = snapshot.replace('best_model', 'epoch_'+str(args.max_epochs-1))
    if not os.path.exists(snapshot):
        raise FileNotFoundError(f"找不到模型文件，请检查路径是否正确: {snapshot}")
    net.load_state_dict(torch.load(snapshot))
    snapshot_name = snapshot_path.split('/')[-1]

    log_folder = './test_log/test_log_' + args.exp + '/' + net.__class__.__name__
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(filename=log_folder + '/'+snapshot_name+".txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(snapshot_name)

    if args.is_savenii:
        args.test_save_dir = './predictions'
        test_save_path = os.path.join(args.test_save_dir, args.exp, snapshot_name)
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    tb_log_dir = log_folder + '/tensorboard'
    os.makedirs(tb_log_dir, exist_ok=True)
    test_writer = SummaryWriter(tb_log_dir)
    inference(args, net, test_save_path,writer=test_writer)
    test_writer.close()


