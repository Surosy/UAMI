import os                      # 文件路径、环境变量等
import copy                    # 深拷贝（这里用于拷贝 EMA 模型）
import cv2                     # OpenCV（本文件里基本没用到，可能遗留）
import numpy as np             # 数值库（用于随机概率等）
import torch                   # PyTorch 主库
import torch.nn as nn          # 神经网络模块

from tqdm import tqdm          # 进度条
import torch.nn.functional as F  # 函数式接口（本文件里多处用到 mse 等）

from torch import optim        # 优化器
import torchvision.utils as vutils  # 保存拼图用（test()里用到）

import torch.nn.functional as F     # 重复导入（可删，不影响运行）
from utilsmia import *             # 你自定义工具：get_data / setup_logging / save_fimages 等

from modules import *              # 你自定义模块：EMA 等（以及可能还有别的）
import logging                     # 日志
from torch.utils.tensorboard import SummaryWriter  # TensorBoard 记录

from model import *                # 你定义的模型：UNet_conditional / Classifier 等
import matplotlib.pyplot as plt    # 画 loss 曲线

# CUDA 设备编号顺序（按 PCI 顺序更稳定）
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# 限定本进程可见 GPU 为 0 和 3（进程内部会映射为 cuda:0, cuda:1）
os.environ["CUDA_VISIBLE_DEVICES"] = "0, 3"

# 配置 logging 输出格式
logging.basicConfig(
    format="%(asctime)s - %(levelname)s: %(message)s",
    level=logging.INFO,
    datefmt="%I:%M:%S"
)


class Diffusion:
    """
    这个类封装了“扩散过程”的关键公式：

    1) 前向扩散（加噪）: x -> x_t
    2) 反向采样（去噪生成）: 从随机噪声逐步生成图像

    注意：这里训练时用 noise_images() 得到 (x_t, epsilon)；
         采样时用 sample() 从噪声生成图像（带 CFG）。
    """

    def __init__(self, noise_steps=1500, beta_start=1e-4, beta_end=0.02, img_size=64, device="cuda"):
        # T：扩散步数（越大采样越慢，理论更细）
        self.noise_steps = noise_steps
        # beta 调度起点和终点（线性 beta schedule）
        self.beta_start = beta_start
        self.beta_end = beta_end

        # beta_t 序列
        self.beta = self.prepare_noise_schedule().to(device)
        # alpha_t = 1 - beta_t
        self.alpha = 1. - self.beta
        # alpha_hat_t = cumprod(alpha_t)，用于 closed-form 加噪
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

        # 图像大小与设备
        self.img_size = img_size
        self.device = device

    def prepare_noise_schedule(self):
        # 线性插值生成 beta 序列 [beta_start ... beta_end]
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        """
        前向扩散：给干净图 x 加噪得到 x_t
        公式：x_t = sqrt(alpha_hat_t)*x + sqrt(1-alpha_hat_t)*epsilon

        输入：
        - x: [B,3,H,W]
        - t: [B]（每个样本一个时间步）

        返回：
        - x_t: [B,3,H,W]
        - epsilon: [B,3,H,W]（真实噪声，训练监督信号）
        """
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        epsilon = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * epsilon, epsilon

    def sample_timesteps(self, n):
        # 训练时随机抽 t（避免每次只学某个固定噪声强度）
        return torch.randint(low=1, high=self.noise_steps, size=(n,))

    def sample(self, model, n, labels, cfg_scale=4):
        """
        反向扩散采样：从随机噪声 x_T 开始生成图像。

        参数：
        - model: UNet_conditional（预测噪声 epsilon_theta）
        - n: 生成样本数
        - labels: 条件类别（LongTensor [n]），或 None 表示无条件
        - cfg_scale: classifier-free guidance 强度

        输出：
        - uint8 图像 [n,3,H,W]，值域 0..255
        """
        logging.info(f"Sampling {n} new images....")
        model.eval()  # 生成时用 eval 模式

        with torch.no_grad():  # 不需要梯度
            # 初始化为随机噪声 x_T
            x = torch.randn((n, 3, self.img_size, self.img_size)).to(self.device)

            # 反向从 T->1 去噪
            for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
                # 当前时间步张量 [n]
                t = (torch.ones(n) * i).long().to(self.device)

                # 条件预测噪声 ε_theta(x_t, t, y)
                # 注意：这里 forward 传了 (x, t, labels, True)
                # True 多半表示 label_only 模式（y 是类别 id）
                predicted_noise = model(x, t, labels, True)

                # CFG：同时算 unconditional 与 conditional，然后线性组合增强条件效果
                if cfg_scale > 0:
                    uncond_predicted_noise = model(x, t, None, True)
                    eps1 = (1 + cfg_scale) * predicted_noise
                    eps2 = cfg_scale * uncond_predicted_noise
                    predicted_noise = eps1 - eps2

                # 取当前步的 alpha/alpha_hat/beta（广播到图像形状）
                alpha = self.alpha[t][:, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None]
                beta = self.beta[t][:, None, None, None]

                # 除最后一步外，都注入随机噪声（保证采样多样性）
                if i > 1:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)

                # DDPM 更新公式：x_{t-1} = 1/sqrt(alpha) * (x_t - (1-alpha)/sqrt(1-alpha_hat)*eps) + sqrt(beta)*z
                x = 1 / torch.sqrt(alpha) * (
                        x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise
                ) + torch.sqrt(beta) * noise

        model.train()  # 切回 train（虽然后面通常还在训练循环里）

        # 把 [-1,1] 映射到 [0,1]
        x = (x.clamp(-1, 1) + 1) / 2
        # 转成 uint8 方便保存
        x = (x * 255).type(torch.uint8)
        return x

    def test(self, classifier, model, cfg_scale, device, data_loader, epoch, msg):
        """
        这个 test() 看起来是“重建/反演测试”，但逻辑上并不是严格的 diffusion inversion：
        - 它拿 data_loader 的真实图 data
        - 用 classifier(data) 得到标签 labels
        - 然后从随机噪声开始按 labels 生成 reconstruction
        - 最后算 reconstruction 与 data 的 MSE

        注意：这是“按标签生成”与“真实图像”做像素级 MSE，
              这个指标通常不会很低，因为扩散模型是分布式生成，不会对齐到同一张 data。
        """
        classifier.eval()
        model.eval()
        mse_loss = 0
        plot = True  # 只保存一次对比图

        with torch.no_grad():
            for data, target in data_loader:
                data, labels = data.to(device), target.to(device)

                # 用目标分类器给真实图打“伪标签”（预测标签）
                labels = classifier(data, release=True)
                labels = labels.max(1)[1]
                labels = labels.long()

                n = len(labels)

                # 从随机噪声开始生成（而不是从 data 加噪再反推）
                x = torch.randn((n, 3, self.img_size, self.img_size)).to(self.device)

                for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
                    t = (torch.ones(n) * i).long().to(self.device)

                    # 这里调用 model(x,t,labels) —— 与上面 sample() 的签名不一致
                    # 若你的 UNet_conditional.forward 需要 label_only 参数，这里可能报错或走默认值
                    predicted_noise = model(x, t, labels)

                    if cfg_scale > 0:
                        uncond_predicted_noise = model(x, t, None)
                        eps1 = (1 + cfg_scale) * predicted_noise
                        eps2 = cfg_scale * uncond_predicted_noise
                        predicted_noise = eps1 - eps2

                    alpha = self.alpha[t][:, None, None, None]
                    alpha_hat = self.alpha_hat[t][:, None, None, None]
                    beta = self.beta[t][:, None, None, None]

                    noise = torch.randn_like(x) if i > 1 else torch.zeros_like(x)

                    x = 1 / torch.sqrt(alpha) * (
                            x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise
                    ) + torch.sqrt(beta) * noise

                reconstruction = x

                # 像素级 MSE（注意 reconstruction 与 data 值域可能不同，且生成不是针对 data 的）
                mse_loss += F.mse_loss(reconstruction, data, reduction='sum').item()

                # 只保存一次拼图：上面 16 张是生成，下面 16 张是真实
                if plot:
                    truth = data[0:16]
                    inverse = reconstruction[0:16]
                    out = torch.cat((inverse, truth))

                    # 手工排版：每行 8 个生成 + 8 个真实
                    for i in range(8):
                        out[i * 16:i * 16 + 8] = inverse[i * 8:i * 8 + 8]
                        out[i * 16 + 8:i * 16 + 16] = truth[i * 8:i * 8 + 8]

                    vutils.save_image(
                        out,
                        '/home/zf1/lrk/Diffusion-Models-pytorch-main/results'
                        '/train_DDPM_conditional_MIA_64/recon_{}_{}.png'.format(
                            msg.replace(" ", ""), epoch
                        ),
                        normalize=False
                    )
                    plot = False

        # 除以样本数和像素数（64*64），得到平均 MSE
        mse_loss /= len(data_loader.dataset) * 64 * 64
        print('\nTest inversion model on {} set: Average MSE loss: {:.6f}\n'.format(msg, mse_loss))
        return mse_loss


def train(args):
    """
    训练入口：训练一个“条件 UNet”来做 DDPM 的噪声预测。

    关键点（和模型反演攻击相关）：
    - 条件标签来自“目标分类器 classifier(images)”的预测，而不一定是真实标签。
    - 这样训练出的条件扩散模型更贴近“目标分类器的类别空间/决策边界”，用于后续反演生成更有效。
    """
    print("ready")
    setup_logging(args.run_name)  # 你自己的日志/目录初始化（通常创建 results/models/runs 子目录）
    device = args.device
    print("Preparing")

    OPLoss = []  # 记录每个 epoch 的平均 MSE loss（噪声预测损失）
    dataloader, test1_loader, test2_loader = get_data(args)  # 读取训练与测试集
    print("Data loaded")

    # 1) 加载目标分类器（受攻击模型或其代理）
    classifier = Classifier(nc=args.nc, ndf=args.ndf, nz=args.nz)
    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        classifier = nn.DataParallel(classifier)
    classifier = classifier.cuda()

    # 加载目标分类器 checkpoint
    path = r"/home/zf1/lrk/Federated-Learning-PyTorch-master/adversarial-model-inversion-master/out/classifier64.pth"
    checkpoint = torch.load(path)
    classifier.load_state_dict(checkpoint['model'], False)  # strict=False
    epoch = checkpoint['epoch']
    best_cl_acc = checkpoint['best_cl_acc']
    print("=> loaded classifier checkpoint '{}' (epoch {}, acc {:.4f})".format(path, epoch, best_cl_acc))
    classifier.eval()  # 目标分类器不训练

    # 2) 构建条件扩散 UNet（学习 ε_theta）
    model = UNet_conditional(num_classes=args.num_classes)
    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)
    model = model.cuda()
    print("Model loaded")

    # 3) 优化器、学习率调度器、损失
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, [100, 130], gamma=1 / 3)

    mse = nn.MSELoss()  # DDPM 标准：预测噪声的 MSE
    diffusion = Diffusion(img_size=args.image_size, device=device)

    # TensorBoard 记录器
    logger = SummaryWriter(os.path.join("runs", args.run_name))
    dataloader_len = len(dataloader)

    # 4) EMA：生成时常用 EMA 权重更稳定
    ema = EMA(0.99)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)

    print("Let's Go")

    # 用于“保存最优模型”（按训练 loss 作为 proxy）
    min_loss = 0.63

    # 5) 训练循环
    for epoch in range(args.epochs):
        logging.info(f"Starting epoch {epoch}:")
        pbar = tqdm(dataloader)

        avg_loss, step_cnt = 0, 0

        for i, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            # -------- 条件标签的来源：label_sc 控制 --------
            # label_sc=True：用目标分类器对 images 的预测标签作为条件（label-only 模式）
            if args.label_sc:
                with torch.no_grad():
                    labels = classifier(images, release=True)  # 得到 logits 或特征（取决于实现）
                    labels = labels.max(1)[1]                  # 取 top1 类别 id
                    labels = labels.long()                     # embedding 需要 long

            # label_sc=False：直接用 dataloader 给的 labels（例如真实标签或别的标签形式）
            else:
                labels = labels

            # -------- 训练 DDPM：随机 t，加噪，预测噪声 --------
            t = diffusion.sample_timesteps(images.shape[0]).to(device)
            x_t, noise = diffusion.noise_images(images, t)

            # classifier-free guidance 训练技巧：
            # 以一定概率把 labels 置 None，让模型也学会 unconditional
            if np.random.random() < 0.3:
                labels = None

            # UNet 预测噪声 ε_theta(x_t, t, y)
            # args.label_only 控制 y 的使用形式（True: y 是类别 id；False: 可能走 PCA/特征条件分支）
            predicted_noise = model(x_t, t, labels, args.label_only)

            # MSE 监督：逼近真实噪声 noise
            loss = mse(noise, predicted_noise)

            # 反传与更新
            loss.backward()
            optimizer.step()

            # EMA 更新（用当前模型更新 ema_model）
            ema.step_ema(ema_model, model)

            # 记录与显示
            pbar.set_postfix(MSE=loss.item())
            logger.add_scalar("MSE", loss.item(), global_step=epoch * dataloader_len + i)

            avg_loss += loss.item()
            step_cnt += 1

            # 注意：你把 scheduler.step() 放在 batch 内部，
            # MultiStepLR 通常设计为“每个 epoch step 一次”，这里会导致衰减发生得更早/更快。
            scheduler.step()

        # epoch 平均 loss
        avg_loss = avg_loss / step_cnt
        print("Avg_loss:{}".format(avg_loss))

        # 写训练日志到文件
        with open(os.path.join("results", f"train_log_ir152.txt"), "a+") as f:
            f.write("epoch:{} Avg_loss:{}\n".format(epoch, avg_loss))

        OPLoss.append(avg_loss)

        # 如果 loss 下降且 epoch>100，则保存“当前最优”模型
        if avg_loss < min_loss and epoch > 100:
            min_loss = avg_loss
            torch.save(model.state_dict(), os.path.join("models", args.run_name, f"min_loss_64ckpt.pt"))
            torch.save(ema_model.state_dict(), os.path.join("models", args.run_name, f"min_loss_64ema_ckpt.pt"))
            torch.save(optimizer.state_dict(), os.path.join("models", args.run_name, f"min_loss_64optim.pt"))

        # 每 10 个 epoch（且 epoch>=100）做一次可视化采样保存
        if epoch % 10 == 0 and epoch >= 100:
            # 固定观察的标签集合：0~7 与 265~272（共 16 类）
            labels1 = torch.arange(8).long()
            labels2 = torch.arange(265, 273).long()
            labels = torch.cat([labels1, labels2], dim=0).to(device)

            # 采样生成（当前模型 + EMA 模型）
            sampled_images = diffusion.sample(model, n=len(labels), labels=labels)
            ema_sampled_images = diffusion.sample(ema_model, n=len(labels), labels=labels)

            # 保存图片（你的 save_fimages 通常会做网格/写文件）
            save_fimages(sampled_images, os.path.join("results", args.run_name, f"{epoch}@64.jpg"))
            save_fimages(ema_sampled_images, os.path.join("results", args.run_name, f"{epoch}@_ema64.jpg"))

    # 训练结束画 loss 曲线（注意这里 x1=range(0,150) 与 args.epochs=150 对齐）
    x1 = range(0, 150)
    y1 = OPLoss
    plt.subplot(1, 1, 1)
    plt.plot(x1, y1, ',-')
    plt.title('Test Loss vs epochs')
    plt.ylabel('Test Loss')
    plt.xlabel('Test epochs')
    plt.savefig("recon_loss_ir.jpg")


def launch():
    """
    启动训练：手工构造 args（不从命令行读具体参数）
    """
    import argparse
    print("starting")

    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # 本次训练的 run 名（决定保存目录）
    args.run_name = "CMIA_2023_tifs_p_03"

    # 训练轮数
    args.epochs = 150

    # 目标分类器结构参数
    args.nc = 3
    args.ndf = 128
    args.nz = 530

    # 数据相关
    args.batch_size = 16
    args.test_batch_size = 16
    args.image_size = 64
    args.num_classes = 530
    args.dataset_path = r"/home/zf1/lrk/Diffusion-Models-pytorch-main/datasets/"

    # 训练设备与学习率
    args.device = "cuda"
    args.lr = 3e-4

    # 条件方式：
    # label_only=True：UNet_conditional 用类别 embedding 作为条件（class-conditional）
    args.label_only = True
    # label_sc=True：训练时用“目标分类器预测标签”作为条件（而不是数据集原标签）
    args.label_sc = True

    print("loading")
    train(args)


if __name__ == '__main__':
    # 脚本入口：直接启动训练
    print("no problems")
    launch()

    '''
    下面是你注释掉的“快速采样验证代码”：
    - 加载一个训练好的扩散模型 ckpt
    - 设定某个标签 y=176
    - 采样生成 n=8 张图
    - 再用 classifier 验证这些生成图是否被判为 176
    - 保存生成图
    这一段用于 sanity check，很适合调试生成质量与标签一致性。
    '''