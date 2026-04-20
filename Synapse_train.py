import argparse
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn


from trainer import trainer_datasets

# from networks.unet import UNet
from networks.kadformer import Kadformer

parser = argparse.ArgumentParser()

parser.add_argument('--train_root_path', type=str,
                    default='/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/train_npz', help='train root dir for data')
parser.add_argument('--volume_path', type=str,
                    default='/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/test_vol_h5', help='root dir for validation volume data') #验证的数据集和测试集相同（通用做法）
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--list_dir', type=str,
                    default='data/Student-25/ZhaoXuanJun/Kadformer/Synapse_list', help='list dir')
parser.add_argument('--num_classes', type=int,
                    default=4, help='train_log channel of network')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int,
                    default=300, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=8, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, 
                    default=1, help='total gpu')
parser.add_argument('--deterministic', type=int,  
                    default=0,help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  
                    default=0.001,help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=224, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--device', type=str, 
                    default='cuda:1', help='gpu device')
args = parser.parse_args()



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
    dataset_name = args.dataset

    dataset_config = {
    'Synapse': {
        'train_root_path': '/data/Student-25/ZhaoXuanJun/project_TransUNet/data/Synapse/train_npz',
        'list_dir': '/data/Student-25/ZhaoXuanJun/Kadformer/Synapse_list',  
        'num_classes': 4,
    },
}
    args.num_classes = dataset_config[dataset_name]['num_classes']
    #args.train_root_path = dataset_config[dataset_name]['train_root_path']
    #args.list_dir = dataset_config[dataset_name]['list_dir']
    args.is_pretrain = False

    net = Kadformer(num_classes=args.num_classes).to(args.device)

    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "../model/{}/{}".format(args.exp, net.__class__.__name__)
    snapshot_path = snapshot_path + '_pretrain' if args.is_pretrain else snapshot_path
    snapshot_path = snapshot_path+'_'+str(args.max_iterations)[0:2]+'k' if args.max_iterations != 30000 else snapshot_path
    snapshot_path = snapshot_path + '_epo' +str(args.max_epochs) if args.max_epochs != 30 else snapshot_path
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr) if args.base_lr != 0.01 else snapshot_path
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s'+str(args.seed) if args.seed != 1234 else snapshot_path

    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    trainer = {'Synapse': trainer_datasets}

    trainer[dataset_name](args, net, snapshot_path)