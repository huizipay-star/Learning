import os
import random
import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
import torchvision.transforms as transforms


def random_rot_flip(image, label):  #image是原始图像，label是对应的标签（正确答案）
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size,split):#添加split参数
        self.output_size = output_size
        self.split = split
    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        # 仅在训练阶段进行数据增强,验证和测试阶段保持原样
        if self.split == 'train':
            if random.random() > 0.5:
                image, label = random_rot_flip(image, label)
            elif random.random() > 0.5:
                image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # 双三次插值,它能产生平滑的边缘，保留医学影像的纹理细节。
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)  # 最近邻插值,它能保持标签的离散性，避免在缩放过程中引入不合理的标签值。
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)  
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        list_path = os.path.join(list_dir, self.split + '.txt')
        with open(list_path, 'r') as f:
            self.sample_list = [line.strip() for line in f.readlines() if line.strip()]
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        slice_name = self.sample_list[idx]
        if self.split in ["train", "val", "test"]: 
            # 统一加载 .npz 文件
            data_path = os.path.join(self.data_dir, slice_name + '.npz')
            data = np.load(data_path)
            image, label = data['image'], data['label']
        else:
            # 保留原有的 h5 加载逻辑，以防要跑 3D 测试
            filepath = os.path.join(self.data_dir, "{}.npy.h5".format(slice_name))
            with h5py.File(filepath, 'r') as data:
                image, label = data['image'][:], data['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = slice_name
        return sample