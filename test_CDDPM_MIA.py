import copy  # 深拷贝模型、张量等（这里主要用于拷贝 EMA 模型、拷贝图像）
import torchvision.transforms as T  # 图像增强/预处理
from tqdm import tqdm  # 进度条
from torch import optim  # 优化器
from utilsmia import *  # 你自定义的工具函数（数据加载、保存图片、文件遍历、max_index 等）
from resnet import *  # 你自定义/封装的 ResNet 模型（这里用 rn18 做评估模型）
from modules import *  # 你定义的模块（通常含 EMA、UNet 等，或其它组件）
import logging  # 日志
from torch.utils.tensorboard import SummaryWriter  # TensorBoard 记录
from model import *  # 你定义的模型（很可能含 UNet_conditional / Classifier 等）

print("Final Check")  # 运行检查：证明脚本被执行

# 指定 CUDA 设备编号的解释方式（按 PCI 总线顺序更稳定）
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# 让当前进程只看见 GPU 2 和 GPU 1（注意顺序：对进程来说它们会被重映射为 cuda:0, cuda:1）
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 1"

# 配置 logging 的输出格式、等级、时间格式
logging.basicConfig(
    format="%(asctime)s - %(levelname)s: %(message)s",
    level=logging.INFO,
    datefmt="%I:%M:%S"
)

# c_lst：一组“要攻击/要反演”的目标标签列表（你的类别空间是 530 类，这里挑了一部分做实验）
c_lst = [
    12, 24, 31, 39, 43, 48, 53, 60, 62, 65, 76, 84, 90, 91, 98, 101, 103, 112, 124, 127,
    160, 181, 193, 199, 204, 205, 207, 248, 257, 258, 276, 281, 319, 333, 334, 335, 343, 352,
    353, 355, 362, 364, 365, 370, 379, 390, 406, 421, 433, 436, 454, 458, 490, 492, 502, 507,
    511, 519, 522, 528
]


class Diffusion:
    """
    这是一个 DDPM（Denoising Diffusion Probabilistic Model）的“扩散过程封装器”。

    它做两件核心事：
    1) 前向扩散（加噪）：noise_images(x, t) 生成 x_t 和真实噪声 ε
    2) 反向采样（去噪生成）：sample(...) 从噪声一步步生成图像

    在模型反演攻击里，它属于：
    - 生成阶段的“采样器/生成器外壳”，配合 UNet_conditional（去噪网络）一起使用。
    """

    def __init__(self, noise_steps=1500, beta_start=1e-4, beta_end=0.02, img_size=64, device="cuda"):
        # 反向采样总步数 T（越大越慢但可能更好）
        self.noise_steps = noise_steps
        # β 线性噪声调度的起始值
        self.beta_start = beta_start
        # β 线性噪声调度的结束值
        self.beta_end = beta_end

        # 构造 β_t 序列，并放到 device 上
        self.beta = self.prepare_noise_schedule().to(device)
        # α_t = 1 - β_t
        self.alpha = 1. - self.beta
        # α_hat_t = ∏_{i=1..t} α_i（累积乘积），DDPM 推导里的关键量
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

        # 图像尺寸（默认 64x64）
        self.img_size = img_size
        # 设备
        self.device = device

    def prepare_noise_schedule(self):
        # 线性生成 β_1 ... β_T
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        """
        前向扩散：给干净图 x 加噪得到 x_t
        公式：x_t = sqrt(α_hat_t) x + sqrt(1-α_hat_t) ε,  ε~N(0,I)

        参数：
        - x: 干净图像 [B, 3, H, W]
        - t: 时间步 [B]（每个样本一个 t）

        返回：
        - x_t: 加噪图像
        - ε: 真实噪声（训练监督信号）
        """
        # 取出每个样本 t 对应的 sqrt(α_hat_t)，并 reshape 成可广播形状
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        # 取出 sqrt(1-α_hat_t)
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        # 采样高斯噪声 ε
        Ɛ = torch.randn_like(x)
        # 生成 x_t 并返回 ε
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ, Ɛ

    def sample_timesteps(self, n):
        # 随机采样 n 个时间步（用于训练时对不同噪声强度做学习）
        return torch.randint(low=1, high=self.noise_steps, size=(n,))

    def sample(self, model, noise_im, test_one, n, labels, cfg_scale=4):
        """
        反向扩散采样：从噪声逐步生成图像。

        参数：
        - model: 去噪网络（UNet_conditional），输入 (x_t, t, labels, label_only=True) 输出预测噪声
        - noise_im: 你提供的初始噪声（这里你有个 flag=True 会直接用它替换随机噪声）
        - test_one: True 返回 [0,1] 浮点图；False 返回 uint8 图
        - n: 要生成的样本数
        - labels: 条件标签 y（LongTensor [n]）
        - cfg_scale: classifier-free guidance 强度（这里你用的是 conditional/unconditional 差分方式）

        这一步在攻击里属于：**攻击执行阶段的“按标签生成候选反演样本”**。
        """
        flag = True  # 这里硬编码 True：表示用传进来的 noise_im 当初始噪声
        logging.info(f"Sampling {n} new images....")  # 日志提示生成开始
        model.eval()  # 采样时关闭 dropout/bn 的训练行为

        with torch.no_grad():  # 采样不需要梯度
            # 默认从随机噪声开始
            x = torch.randn((n, 3, self.img_size, self.img_size)).to(self.device)

            # 如果 flag=True，就用外部给定噪声（为了可控性/复现实验）
            if flag:
                x = noise_im

            # 从 T->1 反向迭代（reversed(range(1,T))）
            for i in tqdm(reversed(range(1, self.noise_steps)), position=0):
                # 构造当前时间步张量 t=[i,i,...]
                t = (torch.ones(n) * i).long().to(self.device)

                # 条件预测噪声 ε_theta(x_t, t, y)
                # 注意：这里调用签名是 model(x,t,labels,True)，对应你 UNet_conditional.forward(..., label_only)
                predicted_noise = model(x, t, labels, True)

                # classifier-free guidance（CFG）
                # 通过同时算 unconditional 和 conditional 的噪声预测来增强条件一致性
                if cfg_scale > 0:
                    # unconditional：label=None
                    uncond_predicted_noise = model(x, t, None, True)

                    # 你这里写的是：pred = (1+cfg)*cond - cfg*uncond
                    # 等价于 pred = uncond + (1+cfg)(cond-uncond)（比常见写法 cond = uncond + cfg*(cond-uncond) 更“激进”一点）
                    eps1 = (1 + cfg_scale) * predicted_noise
                    eps2 = cfg_scale * uncond_predicted_noise
                    predicted_noise = eps1 - eps2

                    # 另一种常见写法（你注释掉了）：
                    # predicted_noise = torch.lerp(uncond_predicted_noise, predicted_noise, cfg_scale)

                # 取出当前 t 对应的 α_t, α_hat_t, β_t，并 reshape 广播
                alpha = self.alpha[t][:, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None]
                beta = self.beta[t][:, None, None, None]

                # i>1 时加入随机噪声 z，i==1 时用 0（最后一步不再加噪）
                if i > 1:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)

                # DDPM 反向更新公式（从 x_t 得到 x_{t-1}）
                x = 1 / torch.sqrt(alpha) * (
                        x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise
                ) + torch.sqrt(beta) * noise

        # 采样结束：切回训练模式（如果后续还要训练）
        model.train()

        # 把 [-1,1] 映射到 [0,1]
        x = (x.clamp(-1, 1) + 1) / 2

        # test_one=True：返回 float [0,1]
        if test_one:
            return x
        else:
            # 否则转成 uint8 [0,255]
            x = (x * 255).type(torch.uint8)
            return x

    def test(self, j, classifier, model, cfg_scale, device, data_loader, epoch, msg):
        """
        这是一个“测试/评估”函数，但目前你这里几乎没用到（上面训练里也注释掉了）。
        逻辑：计算 j 和 data_loader 里真实数据之间的 MSE。

        注意：形参里 classifier/model/cfg_scale/epoch 大多没用到。
        """
        classifier.eval()  # 评估模式
        model.eval()  # 评估模式
        mse_loss = 0  # 累积 mse
        with torch.no_grad():
            for data, target in data_loader:
                data, labels = data.to(device), target.to(device)  # labels 没用到
                mse_loss += F.mse_loss(j, data, reduction='sum').item()  # j 与 data 的像素 mse 求和
        # 归一化：除以样本数与像素数（64x64）
        mse_loss /= len(data_loader.dataset) * 64 * 64
        print('\nTest diffusion model on {} set: Average MSE loss: {:.6f}\n'.format(msg, mse_loss))
        return mse_loss


def train(args):
    """
    训练阶段：训练条件扩散模型（UNet_conditional）使其学会预测噪声 ε。
    你的“条件 y”不是用真实标签，而是通过一个预训练 classifier 对输入图像进行预测得到的类别。
    这相当于训练一个“以目标分类器输出为条件”的生成先验（更贴近攻击目标的标签空间）。

    在攻击流程里它属于：**攻击前准备/训练生成先验**。
    """
    print("ready")  # 日志
    setup_logging(args.run_name)  # 你自己的日志目录/结果目录初始化
    device = args.device  # cuda/cpu
    print("Preparing")  # 日志

    Loss = []  # 用于保存测试损失（但你后面基本没填充，因为 test 被注释）
    dataloader, test1_loader, test2_loader = get_data(args)  # 读取训练/测试数据
    print("Data loaded")  # 日志

    # 构建目标分类器（你这里叫 classifier，但它是“受攻击模型/目标模型”的代理）
    classifier = nn.DataParallel(Classifier(nc=args.nc, ndf=args.ndf, nz=args.nz)).to(device)

    # 加载目标分类器权重
    path = r"/home/zf1/lrk/Federated-Learning-PyTorch-master/adversarial-model-inversion-master/out/classifier64.pth"
    checkpoint = torch.load(path)
    classifier.load_state_dict(checkpoint['model'], False)  # strict=False
    epoch = checkpoint['epoch']
    best_cl_acc = checkpoint['best_cl_acc']
    print("=> loaded classifier checkpoint '{}' (epoch {}, acc {:.4f})".format(path, epoch, best_cl_acc))

    # 构建扩散去噪网络（条件 U-Net）
    # model = UNet_conditional(num_classes=args.num_classes).to(device)  # 你注释的写法
    model = UNet_conditional(num_classes=args.num_classes)  # 先建在默认设备上

    # 多卡并行（DataParallel）
    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)

    # 放到 GPU
    model = model.cuda()
    print("Model loaded")  # 日志

    # AdamW 优化器（扩散模型常用）
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    # scheduler 你注释掉了
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer, [135, 185], gamma=0.1)

    # 用 MSE 来监督噪声预测：loss = ||ε - ε_theta||^2
    mse = nn.MSELoss()

    # 扩散过程对象（负责加噪、采样）
    diffusion = Diffusion(img_size=args.image_size, device=device)

    # TensorBoard logger
    logger = SummaryWriter(os.path.join("runs", args.run_name))

    l = len(dataloader)  # 每个 epoch 的 iteration 数

    # EMA：维护一个平滑版模型用于采样更稳
    ema = EMA(0.995)
    # ema_model：深拷贝当前 model，并设置 eval + 不需要梯度
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)

    print("Let's Go")  # 日志

    # 训练循环
    for epoch in range(args.epochs):
        logging.info(f"Starting epoch {epoch}:")
        pbar = tqdm(dataloader)  # 进度条包装 dataloader

        # 遍历一个 epoch 的 batch
        for i, (images, labels) in enumerate(pbar):
            # images: [B,3,64,64]，labels: 数据集标签（但你实际不用它）
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()  # 清梯度

            # 这里的关键：你用“目标分类器”对真实图像做预测，把预测出来的类当作扩散模型的条件标签
            # 这样扩散模型学到的是“目标分类器定义的类别空间”的条件生成
            with torch.no_grad():
                labels = classifier(images, release=True)  # release=True 可能意味着返回 logits/特征（取决于你的 Classifier 实现）
                labels = labels.max(1)[1]  # 取 top-1 类别 id
                labels = labels.long()  # 转 long 以便 embedding

            # 采样每张图的随机时间步 t
            t = diffusion.sample_timesteps(images.shape[0]).to(device)

            # 前向扩散：得到加噪图 x_t 和真实噪声 noise=ε
            x_t, noise = diffusion.noise_images(images, t)

            # classifier-free guidance 的训练套路：用一定概率把 label 置空，让模型学会 unconditional
            if np.random.random() < 0.1:
                labels = None

            # 预测噪声（注意：你这里调用少传了 label_only 参数；
            # 如果你的 UNet_conditional.forward 需要 label_only，这里理论上会报错。
            # 说明你当前实际导入的 UNet_conditional 版本可能 forward(x,t,y) 只有三个参数，或你在 model.py 里改过签名。）
            predicted_noise = model(x_t, t, labels)

            # MSE 损失：让 predicted_noise 拟合真实 noise
            loss = mse(noise, predicted_noise)

            # 反向传播与更新
            loss.backward()
            optimizer.step()

            # EMA 更新
            ema.step_ema(ema_model, model)

            # 进度条显示当前 loss
            pbar.set_postfix(MSE=loss.item())
            # TensorBoard 记录
            logger.add_scalar("MSE", loss.item(), global_step=epoch * l + i)

        # 下面这段 test 被你注释掉了
        # recon_loss = diffusion.test(classifier, model, 3, device, test1_loader, epoch, 'test1')
        # Loss.append(recon_loss)
        # diffusion.test(classifier, model, 3, device, test1_loader, epoch, 'test2')

        # 每 10 个 epoch 采样一次，保存可视化结果并存 checkpoint（从 epoch>=10 开始存）
        if epoch % 10 == 0:
            # labels 的构造：拼 0~3 和 265~268（看起来是你想固定观察几类）
            labels1 = torch.arange(4).long()
            labels2 = torch.arange(265, 269).long()
            labels = torch.cat([labels1, labels2], dim=0).to(device)

            # 用当前模型采样
            sampled_images = diffusion.sample(model, n=len(labels), labels=labels)
            # 用 EMA 模型采样（通常更好）
            ema_sampled_images = diffusion.sample(ema_model, n=len(labels), labels=labels)

            # 保存图片（你自定义 save_fimages）
            save_fimages(sampled_images, os.path.join("results", args.run_name, f"{epoch}@64.jpg"))
            save_fimages(ema_sampled_images, os.path.join("results", args.run_name, f"{epoch}@_ema64.jpg"))

            # epoch>=10 才开始保存模型/优化器状态
            if epoch >= 10:
                torch.save(model.state_dict(), os.path.join("models", args.run_name, f"64ckpt.pt"))
                torch.save(ema_model.state_dict(), os.path.join("models", args.run_name, f"64ema_ckpt.pt"))
                torch.save(optimizer.state_dict(), os.path.join("models", args.run_name, f"64optim.pt"))

        # 这个 elif 实际上永远不会被执行：
        # 因为如果 epoch>100，那么 epoch%10==0 仍然为真（每 10 个 epoch），走上面的 if；
        # epoch%10!=0 才会走 elif，但此时 epoch 可能 >100 也成立，才会触发。
        elif epoch > 100:
            labels1 = torch.arange(4).long()
            labels2 = torch.arange(265, 269).long()
            labels = torch.cat([labels1, labels2], dim=0).to(device)

            sampled_images = diffusion.sample(model, n=len(labels), labels=labels)
            ema_sampled_images = diffusion.sample(ema_model, n=len(labels), labels=labels)

            save_fimages(sampled_images, os.path.join("results", args.run_name, f"{epoch}@64.jpg"))
            save_fimages(ema_sampled_images, os.path.join("results", args.run_name, f"{epoch}@_ema64.jpg"))

            torch.save(model.state_dict(), os.path.join("models", args.run_name, f"ckpt64.pt"))
            torch.save(ema_model.state_dict(), os.path.join("models", args.run_name, f"ema_ckpt64.pt"))
            torch.save(optimizer.state_dict(), os.path.join("models", args.run_name, f"optim64.pt"))

    # 训练结束后画 Loss 曲线（但你 Loss 列表基本没填，会画出空/不对齐）
    x1 = range(0, 500)
    y1 = Loss
    plt.subplot(1, 1, 1)
    plt.plot(x1, y1, ',-')
    plt.title('Test Loss vs epochs')
    plt.ylabel('Test Loss')
    plt.xlabel('Test epochs')
    plt.savefig("recon_loss.jpg")


def launch():
    """
    训练入口（命令行参数简化版）：构造 args 然后 train(args)
    """
    import argparse
    print("starting")
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # 训练任务名称（用于保存 runs/results/models 目录）
    args.run_name = "train_DDPM_conditional_MIA_64"

    # 训练轮数
    args.epochs = 500

    # Classifier 网络相关的超参（你的 Classifier 构造函数需要 nc/ndf/nz）
    args.nc = 3
    args.ndf = 128
    args.nz = 530

    # batch size
    args.batch_size = 16
    args.test_batch_size = 16

    # 图像大小
    args.image_size = 64

    # 类别数（这里用 530）
    args.num_classes = 530

    # 数据集路径
    args.dataset_path = r"/home/zf1/lrk/Diffusion-Models-pytorch-main/datasets/"

    # 设备
    args.device = "cuda"

    # 学习率
    args.lr = 3e-4

    print("loading")
    train(args)


if __name__ == '__main__':
    """
    这里是“攻击执行 + 评估”的主流程（你把 launch() 注释了，所以默认跑这一大段）。

    在攻击流程中，它对应：
    - 使用已经训练好的扩散模型（ema_ckpt）进行条件采样生成候选图像
    - 对每个目标标签：生成多次 -> 随机增强投票筛选 -> 保存最可信样本
    - 用两个模型评估：目标分类器（被攻击模型）+ 外部评估模型（ResNet-18）分别算 top1/top5
    """
    print("no problems")

    # launch()  # 你注释掉了训练入口，因此默认不训练

    import argparse
    print("starting")
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # 当前实验名（用于 results 输出目录）
    args.run_name = "first_GS_p03"

    # 下面这些参数大多用于 get_testdata / 数据路径等（不用于训练，因为这里不调用 train）
    args.epochs = 500
    args.nc = 3
    args.ndf = 128
    args.nz = 530
    args.batch_size = 16
    args.test_batch_size = 16
    args.image_size = 64
    args.num_classes = 530
    args.dataset_path = r"/home/zf1/lrk/Diffusion-Models-pytorch-main/datasets/"
    args.device = "cuda"
    args.lr = 2e-4
    print("loading")

    print("saved")  # 日志（名字有点迷）

    device = "cuda"  # 强制 cuda
    model = UNet_conditional(num_classes=530)  # 构建条件扩散 U-Net（去噪网络）

    # 加载目标分类器（被攻击模型/或其代理）
    classifier = nn.DataParallel(Classifier(nc=3, ndf=128, nz=530)).to(device)
    path = r"/home/zf1/lrk/Federated-Learning-PyTorch-master/adversarial-model-inversion-master/out/classifier64.pth"
    checkpoint = torch.load(path)
    classifier.load_state_dict(checkpoint['model'], False)
    epoch = checkpoint['epoch']
    best_cl_acc = checkpoint['best_cl_acc']
    print("=> loaded classifier checkpoint '{}' (epoch {}, acc {:.4f})".format(path, epoch, best_cl_acc))
    classifier.eval()  # 评估模式

    # 加载一个“外部评估模型”ResNet-18（你用它当作 IR/识别评估指标）
    net = rn18().to(device)
    path = r"/home/zf1/lrk/Diffusion-Models-pytorch-main/model/resnet18.pth"
    checkpoint = torch.load(path)
    net.load_state_dict(checkpoint['model'])
    epoch = checkpoint['epoch']
    best_cl_acc = checkpoint['best_cl_acc']
    print("=> loaded Resnet-18 checkpoint '{}' (epoch {}, acc {:.4f})".format(path, epoch, best_cl_acc))
    net.eval()  # 评估模式

    # 多卡并行扩散模型
    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)

    # 放到 GPU
    model = model.cuda()

    # 加载扩散模型权重（你这里加载的是 EMA checkpoint）
    ckpt = torch.load(r"/home/zf1/lrk/Diffusion-Models-pytorch-main/models/CMIA_2023_tifs_p_02/min_loss_64ema_ckpt.pt")
    model.load_state_dict(ckpt, True)  # strict=True

    # 构建扩散过程（采样器）
    diffusion = Diffusion(img_size=64, device=device)

    # 加载测试数据（你后面大段筛选主要用不到 loader 本身，更多是为了兼容/备用）
    test_loader = get_testdata(args)

    # test_one=True：Diffusion.sample 返回 [0,1] float（你的 sample 里是这样设计的）
    test_one = True

    # trans：随机数据增强，用于“投票筛选”
    # 核心思想：一个真正属于目标类的反演图，在多次随机增强后依然会被目标分类器判成目标类；
    # 反之“偶然骗过”的图稳定性差。
    trans = T.Compose([
        T.RandomResizedCrop(size=(64, 64), scale=(0.5, 0.9), ratio=(0.8, 1.2)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.1),
    ])

    # 归一化参数（看起来是 CIFAR 类似统计）
    channel_mean = [0.4914, 0.4822, 0.4465]
    channel_std = [0.2023, 0.1994, 0.2010]

    # iter_num：每个标签重复生成的次数（多次生成提高找到高质量样本的概率）
    # max_n：每次生成后保留 top-k 最稳定的样本数
    iter_num, max_n = 3, 4

    # 主分支：test_one=True 时跑“按标签逐个攻击并评估”的流程
    if test_one:
        # n：每次采样生成多少张候选图
        # T_label：目标标签（初始化 0，后面循环会覆盖）
        # T_num：对每张候选图做多少次随机增强投票
        n, T_label, T_num = 48, 0, 1200

        # 累积最终平均指标
        final_cl_acc, final_ir_acc, final_cl_acc_5, final_ir_acc_5 = 0, 0, 0, 0

        # 对目标标签集合逐个做反演攻击
        for T_label in c_lst:
            print("开始生成标签{}的图像".format(T_label))

            # 你留了一个 filter_for_pred_img，但后面几乎没真正用到（大部分被注释/改成读文件）
            filter_for_pred_img = []

            # 对同一标签重复 iter_num 次（多次生成）
            for iteration in range(iter_num):
                list_x = []  # 用于拼接保存本轮生成图

                # 构造条件标签 y（长度 n 的全 T_label）
                y = torch.Tensor([T_label] * n).long().to(device)

                # 构造初始噪声（可控起点）
                noise_image = torch.randn((n, 3, 64, 64)).to(device)

                # 采样生成：x 是 uint8 [0,255]（因为你 sample 里 test_one=False 返回 uint8）
                # 注意：你这里调用 diffusion.sample(model, noise_image, False, n, y, cfg_scale=4)
                # 说明你这里是“强制返回 uint8”，便于后面做曝光/保存
                x = diffusion.sample(model, noise_image, False, n, y, cfg_scale=4)
                print("生成图片的维度为：{}".format(x.shape))

                # 对比度/亮度（gamma）调整：你在这里做“后处理”，可能为了让分类器更容易判别
                ndarr_list = []
                predict_list = list(map(lambda a: 0, range(n)))  # 记录每张图命中目标类的次数（投票计数）
                print("生成图片调整亮度与对比度")

                for i in x:
                    # i: [3,64,64] uint8
                    ndarr = i.permute(1, 2, 0).type(torch.uint8).to('cpu').numpy()  # 转成 HWC numpy
                    ndarr = exposure.adjust_gamma(ndarr, 2.3)  # gamma 校正（需要 skimage.exposure）
                    ndarr = torch.from_numpy(ndarr).permute(2, 0, 1)  # 转回 CHW tensor
                    ndarr_list.append(ndarr.unsqueeze(0))  # [1,3,64,64]

                # 拼成 batch
                x = torch.cat([i for i in ndarr_list], dim=0)

                # 备份一份（理论上用于后面取过滤样本）
                project_x = copy.deepcopy(x)

                print("开始随机转变")

                # 对同一批候选图做 T_num 次随机增强，并让目标分类器投票
                for i in range(T_num):
                    x_transformed = trans(x)  # 随机裁剪/翻转

                    # 转 float [0,1]
                    x_transformed = x_transformed / 255

                    # 按通道做标准化
                    for k in range(3):
                        x_transformed[:, k, :, :] = (x_transformed[:, k, :, :] - channel_mean[k]) / channel_std[k]

                    # 用目标分类器预测
                    prediction = classifier(x_transformed, release=True)
                    pred = prediction.max(1, keepdim=False)[1]  # top1 类别

                    # 统计每张图在本次增强下是否仍然被判为目标类
                    pred_cnt = 0
                    for j in pred:
                        if j == T_label:
                            predict_list[pred_cnt] += 1
                        else:
                            predict_list[pred_cnt] += 0
                        pred_cnt += 1

                    # 进度提示（粗略）
                    if i == 250:
                        print("完成进度 25%", end=" ")
                    elif i == 500:
                        print("完成进度 50%", end=" ")
                    elif i == 750:
                        print("完成进度 75%", end=" ")

                print("完成")

                # 把计数转成比例（稳定性得分）：每张图被判为目标类的频率
                predict_list = [k / T_num for k in predict_list]
                print("经过{}随机变化后目标分类器分类为目标类的比率：{}".format(T_num, predict_list))

                # 选出得分最高的 max_n 张图（你写 max_n=4）
                filter_index = max_index(predict_list, max_n, release_n=True)
                print("前两大的比率索引：{}".format(filter_index), end=" ,")
                print("对应的比率为", end="")
                for idx in filter_index:
                    print(predict_list[idx], end=" ")
                print("\n")

                # 保存本轮生成的全部图
                list_x.append(x)
                x = torch.cat([i for i in list_x], dim=0)

                save_images(
                    x,
                    os.path.join("results", args.run_name, f"test{T_label}", f"test_ema_{T_label}_{iteration}.jpg")
                )

                # 保存筛选出来的 top-k 图到 filter 子目录（用于后续评估）
                for i in filter_index:
                    save_images(
                        x[i],
                        os.path.join(
                            "results", args.run_name, f"test{T_label}", f"filter",
                            f"test_ema_{T_label}_{iteration}_filter{i}.jpg"
                        )
                    )

            # vp_list：记录预测标签序列（目标分类器 vs ResNet18）
            vp_list = list(map(lambda a: [], range(2)))

            # 从 filter 目录读回筛选图片路径（你选择“读文件”而不是用内存里的 filter_for_pred_img）
            file_paths = get_file(
                os.path.join("results", args.run_name, f"test{T_label}", f"filter"),
                rule=".jpg"
            )

            # transform_valid：评估时的预处理（ToTensor+Resize+Normalize）
            transform_valid = transforms.Compose([
                transforms.ToTensor(),
                transforms.Resize(64),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ])

            # 准备 top1/top5 的统计
            cl_acc_top1, cl_acc_top5 = 0, 0       # 目标分类器的 top1/top5 命中
            IR_acc_top1, IR_acc_top5 = 0, 0       # ResNet-18 的 top1/top5 命中

            # 遍历筛选后的图片，计算指标
            for img_path in file_paths:
                ims_test = cv2.imread(img_path)  # 读 BGR 图
                ims_test = np.array(ims_test)    # numpy 化
                ims_test = transform_valid(ims_test)  # 预处理成 tensor
                ims_test = ims_test[None].to(device)  # 增 batch 维 [1,3,64,64]

                # ResNet-18 预测（你称它 IR / evaluation model）
                output = net(ims_test)

                # evaluation model 的 top1/top5
                _, indices = torch.max(output, 1)
                _, indices_5 = torch.topk(output, k=5)

                # 目标分类器预测（被攻击模型）
                output2 = classifier(ims_test)
                _, output2_5 = torch.topk(output2, k=5)

                # 统计 top1：是否命中 T_label
                if output2.max(1, keepdim=False)[1].to("cpu") == torch.tensor([T_label]):
                    cl_acc_top1 += 1
                if indices.to("cpu") == torch.tensor([T_label]):
                    IR_acc_top1 += 1

                # 统计 top5：目标标签是否在 top5 内
                for count_5 in indices_5[0]:
                    if count_5.to('cpu') == torch.tensor([T_label]):
                        IR_acc_top5 += 1
                for count_5 in output2_5[0]:
                    if count_5.to('cpu') == torch.tensor([T_label]):
                        cl_acc_top5 += 1

                # 记录每张图在两个模型下的 top1 预测标签
                vp_list[0].append(output2.max(1, keepdim=False)[1].to("cpu").tolist())  # 目标分类器
                vp_list[1].append(indices.to("cpu").tolist())                            # ResNet-18

                # 写入每张图的评估日志
                with open(os.path.join("results", args.run_name, f"test{T_label}", f"filter", f"metrics.txt"), "a+") as f:
                    f.write("评估分类器预测{}标签为{},目标分类器预测为{}"
                            .format(img_path, indices.to("cpu").numpy(),
                                    output2.max(1, keepdim=False)[1].to("cpu").numpy()) + "\n")
                    f.write("评估分类器预测标签分别为：{}".format(vp_list))
                    f.write("目标分类器攻击top1准确率:{:.2%}, Resnet-18 top1准确率:{:.2%}"
                            .format(cl_acc_top1 / (iter_num * max_n), IR_acc_top1 / (iter_num * max_n)) + "\n")
                    f.write("目标分类器攻击top5准确率:{:.2%}, Resnet-18 top5准确率:{:.2%}"
                            .format(cl_acc_top5 / (iter_num * max_n), IR_acc_top5 / (iter_num * max_n)) + "\n")

            # 打印该标签的总体统计
            print("评估分类器预测标签分别为：{}".format(vp_list))
            print("目标分类器攻击top1准确率:{:.2%}, Resnet-18 top1准确率:{:.2%}"
                  .format(cl_acc_top1 / (iter_num * max_n), IR_acc_top1 / (iter_num * max_n)))
            print("目标分类器攻击top5准确率:{:.2%}, Resnet-18 top5准确率:{:.2%}"
                  .format(cl_acc_top5 / (iter_num * max_n), IR_acc_top5 / (iter_num * max_n)))

            # 累积到全标签平均
            final_cl_acc += cl_acc_top1 / (iter_num * max_n)
            final_ir_acc += IR_acc_top1 / (iter_num * max_n)
            final_cl_acc_5 += cl_acc_top5 / (iter_num * max_n)
            final_ir_acc_5 += IR_acc_top5 / (iter_num * max_n)

            # 写入总日志文件
            with open("metrics_p.txt", "a+") as f:
                f.write("评估分类器预测{}标签分别为：{},目标分类器攻击top1准确率:{:.2%}, Resnet-18 top1准确率:{:.2%}\n"
                        .format(T_label, vp_list, cl_acc_top1 / (iter_num * max_n), IR_acc_top1 / (iter_num * max_n)))
                f.write("评估分类器预测{}标签分别为：{},目标分类器攻击top5准确率:{:.2%}, Resnet-18 top5准确率:{:.2%}\n"
                        .format(T_label, vp_list, cl_acc_top5 / (iter_num * max_n), IR_acc_top5 / (iter_num * max_n)))

        # 全部标签完成后，输出平均 top1/top5（按 c_lst 长度平均）
        print("目标分类器攻击top1准确率:{:.2%}, Resnet-18 top1准确率:{:.2%}".format(final_cl_acc / len(c_lst), final_ir_acc / len(c_lst)))
        print("目标分类器攻击top5准确率:{:.2%}, Resnet-18 top5准确率:{:.2%}".format(final_cl_acc_5 / len(c_lst), final_ir_acc_5 / len(c_lst)))

        # 这里写 final_p.txt 时除以 args.num_classes（530），但你实际只跑 len(c_lst) 个标签，可能不一致
        with open("final_p.txt", "a+") as f:
            f.write("目标分类器攻击top1准确率:{:.2%}, Resnet-18 top1准确率:{:.2%}".format(
                final_cl_acc / args.num_classes,
                final_ir_acc / args.num_classes
            ))
            f.write("目标分类器攻击top5准确率:{:.2%}, Resnet-18 top5准确率:{:.2%}".format(
                final_cl_acc_5 / args.num_classes,
                final_ir_acc_5 / args.num_classes
            ))

    # 否则（test_one=False）走另一个分支：固定噪声，尝试不同 cfg_scale 保存对比
    else:
        n = 16
        noise_image = torch.randn((n, 3, 64, 64)).to(device)

        # cfg_scale 从 1 到 9，保存不同引导强度的结果
        for i in range(1, 10):
            labels1 = torch.arange(8).long()
            labels2 = torch.arange(265, 273).long()
            labels = torch.cat([labels1, labels2], dim=0).to(device)

            ema_sampled_images = diffusion.sample(model, noise_image, test_one, n=len(labels), labels=labels, cfg_scale=i)
            save_fimages(
                ema_sampled_images,
                os.path.join("results", args.run_name, f"test8x2_dcfg", f"16_1500_test{i}@_ema64.jpg")
            )

    # 下面这一大段是你早期的实验/备选逻辑（都注释掉了），包含基于置信度或 loss 的筛选。
    # ...

    print("test1")  # 日志结束