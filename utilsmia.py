from __future__ import print_function, division
# 兼容 Python2/3 的语法特性：
# - print_function: 让 print 变成函数调用形式 print(...)
# - division: 让 / 变成真除法（返回 float），避免整数除法行为差异

import os
# 处理文件路径、目录遍历等

import cv2
# OpenCV：这里用于颜色空间转换、滤波等图像处理

import torch
# PyTorch 主库

import torchvision
# torchvision：提供 transforms / utils.make_grid 等常用工具

import numpy as np
# NumPy：读取 npz 数据、数组操作

from skimage import exposure
# skimage.exposure：这里用于 gamma 校正（调整亮度/对比）

from PIL import Image
# PIL：把 numpy array 转成图片对象，配合 torchvision transforms

from torch.utils.data import Dataset
# 自定义数据集需要继承 Dataset

from matplotlib import pyplot as plt
# matplotlib：用于可视化显示图片（这里主要是 debug）

from torch.utils.data import DataLoader
# DataLoader：把 Dataset 打包成 batch 并支持 shuffle、多进程加载


def get_file(path, rule='.jpg'):
    """
    遍历 path 下所有子目录，收集所有后缀为 rule 的文件路径（默认 .jpg）。

    参数:
      path: 根目录
      rule: 文件后缀过滤规则，例如 '.jpg' '.png'

    返回:
      all: 满足后缀条件的文件完整路径列表
    """
    all = []
    # 用 os.walk 递归遍历目录
    for fpathe, dirs, files in os.walk(path):  # fpathe: 当前遍历到的目录；dirs: 子目录列表；files: 文件名列表
        for f in files:
            filename = os.path.join(fpathe, f)  # 拼接出完整文件路径
            if filename.endswith(rule):         # 后缀匹配则收集
                all.append(filename)
    return all


class Mnist(Dataset):
    """
    从 root/mnist64.npz 读取数据，包装成 PyTorch Dataset。

    文件结构假设：
      mnist64.npz 包含两个 key：
        - images: 图像数组（例如 N x H x W 或 N x H x W x C）
        - labels: 标签数组（N）

    参数:
      root: 数据根目录（包含 mnist64.npz）
      transform: 对图像做的 transform（例如 ToTensor/Normalize/Resize）
      target_transform: 对标签做的 transform
      train: True 取前 50% 作为训练集；False 取后 50% 作为测试集
      test_free: True 时固定随机种子并打乱顺序，使划分“随机但可复现”
    """
    def __init__(self, root, transform=None, target_transform=None, train=True, test_free=True):
        self.root = os.path.expanduser(root)
        # expanduser 支持把 "~" 展开成用户目录

        self.transform = transform
        self.target_transform = target_transform

        # 读取 npz 文件
        input = np.load(os.path.join(self.root, 'mnist64.npz'))
        data = input['images']   # 图像数据
        labels = input['labels'] # 标签数据

        # （注释掉的代码）按每个像素位置做 min-max 归一化：
        # v_min = data.min(axis=0)
        # v_max = data.max(axis=0)
        # data = (data - v_min) / (v_max - v_min)

        # test_free 为 True：固定种子并打乱数据顺序（保证可复现）
        if test_free:
            np.random.seed(666)
            perm = np.arange(len(data))  # 生成 [0,1,...,N-1]
            np.random.shuffle(perm)      # 原地打乱
            data = data[perm]
            labels = labels[perm]

        # train=True: 取前 50%；train=False: 取后 50%
        if train:
            self.data = data[0:int(0.5 * len(data))]
            self.labels = labels[0:int(0.5 * len(data))]
        else:
            self.data = data[int(0.5 * len(data)):]
            self.labels = labels[int(0.5 * len(data)):]

    def __len__(self):
        # Dataset 必须实现：返回样本数量
        return len(self.data)

    def __getitem__(self, index):
        # Dataset 必须实现：返回单个样本 (img, target)
        img, target = self.data[index], self.labels[index]

        # numpy array -> PIL Image（方便使用 torchvision transforms）
        img = Image.fromarray(img)

        # 对图像执行 transform（例如 ToTensor/Resize/Normalize）
        if self.transform is not None:
            img = self.transform(img)

        # 对标签执行 target_transform（例如 int->tensor）
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


class Mnist_5(Dataset):
    """
    MNIST 的一个子版本：从 mnist64_04.npz 读取（看命名可能是只保留 0~4 或 0&4 之类）。

    和 Mnist 的区别：
      - 文件名不同：mnist64_04.npz
      - train/test 划分比例不同：train 80%，test 20%
    """
    def __init__(self, root, transform=None, target_transform=None, train=True, test_free=True):
        self.root = os.path.expanduser(root)
        self.transform = transform
        self.target_transform = target_transform

        input = np.load(os.path.join(self.root, 'mnist64_04.npz'))
        data = input['images']
        labels = input['labels']

        if test_free:
            np.random.seed(666)
            perm = np.arange(len(data))
            np.random.shuffle(perm)
            data = data[perm]
            labels = labels[perm]

        # train=True: 取前 80%；train=False: 取后 20%
        if train:
            self.data = data[0:int(0.8 * len(data))]
            self.labels = labels[0:int(0.8 * len(data))]
        else:
            self.data = data[int(0.8 * len(data)):]
            self.labels = labels[int(0.8 * len(data)):]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img, target = self.data[index], self.labels[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


class FaceScrub(Dataset):
    """
    FaceScrub 数据集读取器：从 facescrub_color1.npz 读取演员(actor)和女演员(actress)的图片与标签，
    然后拼接成一个整体数据集。

    文件结构假设：
      facescrub_color1.npz 含 key：
        - actor_images, actor_labels
        - actress_images, actress_labels

    train/test 划分：train 80%，test 20%
    """
    def __init__(self, root, transform=None, target_transform=None, train=True, test_free=True):
        self.root = os.path.expanduser(root)
        self.transform = transform
        self.target_transform = target_transform

        input = np.load(os.path.join(self.root, 'facescrub_color1.npz'))

        actor_images = input['actor_images']
        actor_labels = input['actor_labels']
        actress_images = input['actress_images']
        actress_labels = input['actress_labels']

        # 把 actor 和 actress 合并到同一个数据集中
        data = np.concatenate([actor_images, actress_images], axis=0)
        labels = np.concatenate([actor_labels, actress_labels], axis=0)

        if test_free:
            np.random.seed(666)
            perm = np.arange(len(data))
            np.random.shuffle(perm)
            data = data[perm]
            labels = labels[perm]

        # train 80% / test 20%
        if train:
            self.data = data[0:int(0.8 * len(data))]
            self.labels = labels[0:int(0.8 * len(data))]
        else:
            self.data = data[int(0.8 * len(data)):]
            self.labels = labels[int(0.8 * len(data)):]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img, target = self.data[index], self.labels[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


class CelebA(Dataset):
    """
    CelebA 数据集读取器：从 celebA_ir_color.npz 读取。

    文件结构假设：
      celebA_ir_color.npz 含 key：
        - celeba: 图像数组
        - label: 标签数组

    注意：这里没有 train/test 划分，直接把全部数据交给外部 DataLoader 处理。
    """
    def __init__(self, root, transform=None, target_transform=None):
        self.root = os.path.expanduser(root)
        self.transform = transform
        self.target_transform = target_transform

        input = np.load(os.path.join(self.root, 'celebA_ir_color.npz'))
        data = input['celeba']
        labels = input['label']

        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img, target = self.data[index], self.labels[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


def plot_images(images):
    """
    把一个 batch 的 tensor 图片拼起来用 matplotlib 显示（主要用于 debug）。
    images: Tensor，形状通常是 [B, C, H, W]
    """
    print("testtesttest")
    plt.figure(figsize=(64, 64))
    print("test2")

    # 这里做了一个“手工拼图”：
    # - torch.cat([i for i in images.cpu()], dim=-1) 会把 batch 维拆成多张图后沿宽度拼接
    # - 外层再沿高度 dim=-2 拼接（这里其实只有一行）
    # - permute(1,2,0) 把 [C,H,W] 变成 [H,W,C] 才能 plt.imshow
    plt.imshow(torch.cat([
        torch.cat([i for i in images.cpu()], dim=-1),
    ], dim=-2).permute(1, 2, 0).cpu())

    print("test3")
    # plt.show() 被注释掉：可能作者不希望阻塞训练/运行流程


def save_images(images, path, **kwargs):
    """
    将一批图片保存成 grid 图（常用于训练过程可视化）。
    images: Tensor [B,C,H,W]
    path: 保存路径
    kwargs: 传给 torchvision.utils.make_grid（例如 nrow=8, padding=2, normalize=True）
    """
    grid = torchvision.utils.make_grid(images, **kwargs)       # 生成网格图 [C,H',W']
    ndarr = grid.permute(1, 2, 0).to('cpu').numpy()            # -> [H',W',C] numpy
    ndarr = cv2.cvtColor(ndarr, cv2.COLOR_RGB2BGR)             # RGB -> BGR（OpenCV默认BGR）
    ndarr = cv2.medianBlur(ndarr, 1)                           # 中值滤波（ksize=1 基本等于不滤）
    im = Image.fromarray(ndarr)                                # numpy -> PIL
    im.save(path)                                              # 保存


def max_index(lst_int, max_n, release_n=True):
    """
    返回列表中“最大值索引”或“前 max_n 大的索引”。

    参数:
      lst_int: list 或 numpy array
      max_n: 前 n 大
      release_n:
        - True: 返回前 max_n 大的索引（无序，np.argpartition 特性）
        - False: 返回所有等于最大值的索引（可能多个并列最大）

    返回:
      index: 索引列表
    """
    if release_n:
        # np.argpartition 用于快速找前 n 大的位置（不保证排序）
        index = list(np.argpartition(lst_int, -max_n)[-max_n:])
    else:
        # 找所有等于最大值的索引
        index = []
        max_n = max(lst_int)
        for i in range(len(lst_int)):
            if lst_int[i] == max_n:
                index.append(i)

    return index


def unmake_grid(grid, nrow=8, padding=2):
    """
    试图把 torchvision.make_grid 生成的 grid 再拆回单张图片。

    参数:
      grid: [C, H', W'] 的 Tensor（make_grid 输出）
      nrow: 每行图片数量
      padding: 图片间 padding

    返回:
      - 如果能 stack：返回 [B,C,H,W] Tensor
      - 否则返回 list（当最后一行不满等情况可能 stack 失败）
    """
    # 通道数
    c = grid.shape[0]

    # 反推单张图的高宽：
    # H' = nrow*H + (nrow+1)*padding  => H = (H' - (nrow+1)*padding)//nrow
    h = (grid.shape[1] - (nrow + 1) * padding) // nrow
    w = (grid.shape[2] - (nrow + 1) * padding) // nrow

    # 沿高度切成多行（每行高 h + padding）
    rows = torch.split(grid, h + padding, dim=1)

    # 去掉每行上下 padding
    rows = [row[:, padding:-padding, :] for row in rows if row.shape[1] > padding]

    # 每行再沿宽度切成多张（每张宽 w + padding）
    images = [torch.split(row, w + padding, dim=2) for row in rows]

    # 去掉每张左右 padding，展开为 list
    images = [image[:, :, padding:-padding] for row in images for image in row if image.shape[2] > padding]

    # 尝试 stack 成 batch Tensor
    try:
        images = torch.stack(images)
        return images
    except RuntimeError:
        return images


def save_fimages(images, path, **kwargs):
    """
    保存图片 grid，但额外做 gamma 调整（让图像更“亮/对比更明显”），
    并把 tensor 转成 uint8 形式再保存。

    注意：
      - images 如果是 float 0~1，直接转 uint8 会变成 0 或 1（几乎全黑），
        所以这里的逻辑对输入的数值范围有隐含要求。
    """
    print("test4")
    grid = torchvision.utils.make_grid(images, **kwargs)

    # 转成 uint8：如果 grid 是 0~255 的 float 还可以；如果是 0~1 会几乎全黑
    ndarr = grid.permute(1, 2, 0).type(torch.uint8).to('cpu').numpy()

    # gamma 校正：gamma>1 往往让暗部更暗/亮部更亮（取决于实现定义）
    ndarr = exposure.adjust_gamma(ndarr, 2.5)

    print("test5")
    ndarr = cv2.cvtColor(ndarr, cv2.COLOR_RGB2BGR)
    ndarr = cv2.medianBlur(ndarr, 1)
    im = Image.fromarray(ndarr)
    print("test6")
    im.save(path)


def poincare_loss(outputs, targets, xi=1e-4):
    """
    Poincaré loss（常见于双曲空间/层级分类的度量学习思路的一种变体）。

    参数:
      outputs: 模型输出 logits 或 embedding，形状 [B, D]
      targets: 目标类别 index，形状 [B]
      xi: 一个很小的常数，用于让 one-hot 不要到达边界（数值稳定）

    返回:
      loss: 每个样本的 loss（Tensor，形状 [B]）
    """
    # 1) 按 L1 范数归一化输出向量（每个样本）
    u = outputs / torch.norm(outputs, p=1, dim=-1).unsqueeze(1)

    # 2) 构造目标 one-hot（减去 xi 并 clip），再放到同设备
    # torch.eye(outputs.shape[-1])[targets] 得到 [B, D] 的 one-hot
    v = torch.clip(torch.eye(outputs.shape[-1])[targets] - xi, 0, 1).unsqueeze(0)
    # 注意：这里 unsqueeze(0) 会把 v 变成 [1, B, D]，这和 u [B,D] 广播时要小心
    v = v.to(u.device)

    # 3) 计算范数平方
    u_norm_squared = torch.norm(u, p=2, dim=1) ** 2
    v_norm_squared = torch.norm(v, p=2, dim=1) ** 2
    diff_norm_squared = torch.norm(u - v, p=2, dim=1) ** 2

    # 4) Poincaré ball 的距离相关项 delta
    delta = 2 * diff_norm_squared / ((1 - u_norm_squared) * (1 - v_norm_squared))

    # 5) 通过 arccosh 形成距离/损失
    loss = torch.arccosh(1 + delta)
    return loss


def get_data(args):
    """
    构造训练/测试 DataLoader 的工具函数。

    当前“启用”的配置是：
      - dataset = CelebA(args.dataset_path, ...)
      - test1_set = FaceScrub(..., train=True)
      - test2_set = FaceScrub(..., train=False)

    注意：函数里有大量注释掉的替代方案（MNIST版本、不同 transform 等）。
    """
    # 作者原本可能想用更复杂的数据增强（注释掉了）
    # transforms = torchvision.transforms.Compose([
    #     torchvision.transforms.Resize(80),
    #     torchvision.transforms.RandomResizedCrop(args.image_size, scale=(0.8, 1.0)),
    #     torchvision.transforms.ToTensor(),
    #     torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    # ])

    # 当前实际使用的 transform：转 tensor + resize 到 64
    # 注意：ToTensor() 会把 PIL 的 [0,255] 转成 float [0,1]
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Resize(64),
    ])

    # 主训练数据：CelebA（从 npz）
    dataset = CelebA(args.dataset_path, transform=transform)

    # test1：FaceScrub 的 train split
    test1_set = FaceScrub(args.dataset_path, transform=transform, train=True)

    # test2：FaceScrub 的 test split
    test2_set = FaceScrub(args.dataset_path, transform=transform, train=False)

    # 训练 dataloader：shuffle=True
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # 测试 dataloader：shuffle=False
    test1_loader = DataLoader(test1_set, batch_size=args.test_batch_size, shuffle=False)
    test2_loader = DataLoader(test2_set, batch_size=args.test_batch_size, shuffle=False)

    # 下面是 MNIST 的替代数据方案（注释掉）
    # transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), torchvision.transforms.Resize(64), ])
    # dataset = Mnist(args.dataset_path, transform=transform, train=False)
    # test1_set = Mnist(args.dataset_path, transform=transform, train=True)
    # test2_set = Mnist(args.dataset_path, transform=transform, train=False)
    # dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    # test1_loader = DataLoader(test1_set, batch_size=args.test_batch_size, shuffle=False)
    # test2_loader = DataLoader(test2_set, batch_size=args.test_batch_size, shuffle=False)

    return dataloader, test1_loader, test2_loader


def get_testdata(args):
    """
    构造一个“专用测试 DataLoader”：
      - 使用 FaceScrubtest 数据集
      - batch_size=1
      - shuffle=False
    """
    transforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

    # FaceScrubtest(train=False, test_free=False) 表示：
    # - 不做 train/test 划分（内部直接取全量 data）
    # - 不打乱数据（test_free=False）
    test1_set = FaceScrubtest(args.dataset_path, transform=transforms, train=False, test_free=False)

    # batch_size=1：逐张取样
    test1_loader = DataLoader(test1_set, batch_size=1, shuffle=False)

    return test1_loader


class FaceScrubtest(Dataset):
    """
    一个“特殊的 FaceScrub 测试集”。
    其特点是：
      - 仍从 facescrub_color1.npz 读取
      - 但随后用 actor_labels == 4 找到某个范围，并从 actor_images 中切出一段 data
        看起来是在挑某个身份/类别的连续样本做可视化或定向测试

    ⚠️ 注意：这里的筛选逻辑有些怪：
      idx = np.where(actor_labels == 4)
      data = np.array([i for i in actor_images[idx[0][0]:idx[0][-1] + 1]])
    它没有用 idx 做“离散索引”，而是假设这些样本在 actor_images 里是连续的区间。
    如果数据不是按 label 排序/不连续，这个切片会包含混入的其他类别。
    """
    def __init__(self, root, transform=None, target_transform=None, train=True, test_free=True):
        self.root = os.path.expanduser(root)
        self.transform = transform
        self.target_transform = target_transform

        input = np.load(os.path.join(self.root, 'facescrub_color1.npz'))
        actor_images = input['actor_images']
        actor_labels = input['actor_labels']
        actress_images = input['actress_images']
        actress_labels = input['actress_labels']

        # 先拼接（但后面又改 data）
        data = np.concatenate([actor_images, actress_images], axis=0)
        labels = np.concatenate([actor_labels, actress_labels], axis=0)

        # 找 actor_labels == 4 的索引
        idx = np.where(actor_labels == 4)

        # 这里假设 idx 的最小到最大索引形成一个连续区间，从 actor_images 里切片
        data = np.array([i for i in actor_images[idx[0][0]:idx[0][-1] + 1]])

        # test_free=True 则打乱
        if test_free:
            np.random.seed(666)
            perm = np.arange(len(data))
            np.random.shuffle(perm)
            data = data[perm]
            labels = labels[perm]

        # train=True: 取前 80%
        # train=False: 这里直接取全部 data（data[0:]）
        if train:
            self.data = data[0:int(0.8 * len(data))]
            self.labels = labels[0:int(0.8 * len(data))]
        else:
            self.data = data[0:]
            self.labels = labels[0:]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img, target = self.data[index], self.labels[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


def setup_logging(run_name):
    """
    创建实验输出目录结构，避免保存模型/结果时找不到路径。

    目录结构：
      models/
      results/
      models/{run_name}/
      results/{run_name}/
    """
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs(os.path.join("models", run_name), exist_ok=True)
    os.makedirs(os.path.join("results", run_name), exist_ok=True)
