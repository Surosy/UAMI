import torch
import torch.nn as nn
import torch.nn.functional as F

# 用于快速验证脚本是否运行到这里（调试用）
print("Hello")


def PCA_svd(X, k, center=True):
    """
    使用 SVD 做 PCA，返回前 k 个主成分（components）。
    典型用途：把高维条件 y 压到 time_dim 维，然后加到时间嵌入 t 上（当作条件注入的一种方式）。

    参数：
    - X: 输入矩阵，形状通常是 [n, d]（n 个样本，每个 d 维）
    - k: 需要保留的主成分个数
    - center: 是否对数据做中心化（减去均值）

    返回：
    - components: 主成分矩阵，形状 [d, k]（注意这里返回的是 V 的前 k 行转置）
    """
    # n 是样本数（行数）
    n = X.size()[0]

    # 构造全 1 向量，用来做中心化矩阵 h = (1/n) 11^T
    ones = torch.ones(n).view([n, 1])

    # 若 center=True：h = (1/n) 11^T；否则 h=0（不中心化）
    h = ((1 / n) * torch.mm(ones, ones.t())) if center else torch.zeros(n * n).view([n, n])

    # H = I - h：中心化投影矩阵，使得 X_center = HX 相当于对每个特征减去均值（按样本维度）
    H = torch.eye(n) - h

    # ⚠️ 这里强行把 H 放到 cuda（GPU）
    # 如果你的 X 在 CPU 或者你没有 GPU，会直接报错。
    # 更稳妥的写法通常是 H = H.to(X.device)，但这里按原逻辑保留。
    H = H.cuda()

    # X_center: 中心化后的数据；这里转成 double 提升数值精度
    X_center = torch.mm(H.double(), X.double())

    # 对中心化后的矩阵做 SVD：X_center ≈ U diag(S) V^T
    u, s, v = torch.svd(X_center)

    # 取前 k 个主成分（这里取 v 的前 k 行，再转置）
    # v 在 torch.svd 返回里通常是 V（形状 [d, d]）
    components = v[:k].t()

    # 常见 PCA 还会用 explained_variance = s^2/(n-1)，这里注释掉了
    # explained_variance = torch.mul(s[:k], s[:k])/(n-1)

    return components


class EMA:
    """
    EMA（Exponential Moving Average）指数滑动平均。
    训练扩散模型/生成模型时很常用：维护一个“平滑版”的模型参数 ema_model，
    推理/采样时用 ema_model 往往更稳定、效果更好。

    主要行为：
    - step_ema：在训练 step 内调用，早期直接拷贝参数，过了阈值再开始做指数平均
    """
    def __init__(self, beta):
        super().__init__()
        # beta 越接近 1，平均越“慢”，越平滑
        self.beta = beta
        # 记录更新次数
        self.step = 0

    def update_model_average(self, ma_model, current_model):
        """
        用 current_model 的参数更新 ma_model（moving average model）。
        逐参数做：ma = beta * ma + (1-beta) * current
        """
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            # old_weight: EMA 模型当前权重；up_weight: 当前训练模型权重
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        """核心 EMA 公式。"""
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(self, ema_model, model, step_start_ema=2000):
        """
        每一步训练调用一次。
        - 在 step_start_ema 之前：直接把 ema_model 重置为 model（避免初期 EMA 偏差太大）
        - 之后：进入 EMA 更新
        """
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

    def reset_parameters(self, ema_model, model):
        """把 ema_model 的参数完全拷贝成 model 当前参数。"""
        ema_model.load_state_dict(model.state_dict())


class SelfAttention(nn.Module):
    """
    Self-Attention 模块：对特征图做多头自注意力（MHA）。
    用法：把 [B, C, H, W] 展平成序列 [B, HW, C] 做注意力，再 reshape 回来。
    """
    def __init__(self, channels, size):
        super(SelfAttention, self).__init__()
        # channels = C；size = H = W（这里假设输入特征图是正方形）
        self.channels = channels
        self.size = size

        # MultiheadAttention：embed_dim=channels，4 个头，batch_first=True 表示输入是 [B, L, C]
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)

        # LayerNorm：对最后一维 channels 做归一化
        self.ln = nn.LayerNorm([channels])

        # 一个简单的前馈网络（Transformer 的 FFN 变体）：LN -> Linear -> GELU -> Linear
        # 同时使用残差连接
        self.ff_self = nn.Sequential(
            nn.LayerNorm([channels]),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        返回：同形状 [B, C, H, W]
        """
        # reshape：把空间维度拉平成序列长度 L=H*W，然后交换轴得到 [B, L, C]
        x = x.view(-1, self.channels, self.size * self.size).swapaxes(1, 2)

        # 注意力前做 LayerNorm（常见做法：Pre-LN）
        x_ln = self.ln(x)

        # 自注意力：Q=K=V=x_ln
        attention_value, _ = self.mha(x_ln, x_ln, x_ln)

        # 残差 1：attention 输出 + 原输入
        attention_value = attention_value + x

        # 残差 2：FFN 输出 + (attention_value)
        attention_value = self.ff_self(attention_value) + attention_value

        # 调试打印（原作者注释掉）
        '''
        print("x's shape:{}, attention's shape:{}".format(x.shape, attention_value.shape))
        print("output's shape:{}".format(attention_value.swapaxes(2, 1).view(-1, self.channels, self.size, self.size).shape))
        '''

        # 变回 [B, C, H, W]
        return attention_value.swapaxes(2, 1).view(-1, self.channels, self.size, self.size)


class DoubleConv(nn.Module):
    """
    U-Net 的基础卷积块：Conv -> GN -> GELU -> Conv -> GN
    可选 residual=True：输出为 GELU(x + conv(x))，类似 ResNet 小残差块。
    """
    def __init__(self, in_channels, out_channels, mid_channels=None, residual=False):
        super().__init__()
        self.residual = residual

        # mid_channels 默认等于 out_channels
        if not mid_channels:
            mid_channels = out_channels

        # 注意：这里 GroupNorm(1, C) 等价于“按通道做归一化”的一种形式（类似 LayerNorm 的味道）
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
        )

    def forward(self, x):
        # residual 分支：让梯度更稳一些
        if self.residual:
            return F.gelu(x + self.double_conv(x))
        else:
            return self.double_conv(x)


class Down(nn.Module):
    """
    U-Net 下采样块：
    - MaxPool2d(2)：H,W 减半
    - DoubleConv(in->in, residual=True)：先做残差卷积
    - DoubleConv(in->out)：通道数变大

    同时注入时间嵌入 t：
    - 用 emb_layer 把 t（维度 emb_dim）投影到 out_channels
    - reshape 成 [B, out_channels, 1, 1] 再广播到特征图大小
    - 与卷积特征相加（Add conditioning）
    """
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()

        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels),
        )

        # 时间嵌入投影层：SiLU + Linear(emb_dim -> out_channels)
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

    def forward(self, x, t):
        # 下采样 + 卷积提特征
        x = self.maxpool_conv(x)

        # 把时间嵌入投影到通道数，并广播到空间维度
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])

        # 条件注入：直接相加
        return x + emb


class Up(nn.Module):
    """
    U-Net 上采样块：
    - ConvTranspose2d：上采样（H,W *2），并把通道从 in_channels -> out_channels
    - 与 skip connection 拼接：cat([skip_x, x], dim=1)
    - DoubleConv 融合特征
    - 同样把时间嵌入加进去
    """
    def __init__(self, in_channels, out_channels, emb_dim=256):
        super().__init__()

        # 原作者注释了 bilinear upsample，改用转置卷积（可学习上采样）
        # self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)

        # 注意：cat 后通道数会变成 in_channels（因为 skip_x 的通道 + x 的通道）
        self.conv = nn.Sequential(
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels, in_channels // 2),
        )

        # 时间嵌入投影层
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

    def forward(self, x, skip_x, t):
        # 上采样
        x = self.up(x)

        # 拼接 skip connection（U-Net 的关键）
        x = torch.cat([skip_x, x], dim=1)

        # 卷积融合
        x = self.conv(x)

        # 时间嵌入注入（广播到空间）
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])

        return x + emb


class UNet(nn.Module):
    """
    无条件 U-Net（用于扩散模型时：输入 x_t 和 t，输出预测噪声/残差）。
    结构特点：
    - Encoder/Decoder 典型 U-Net
    - 在多个尺度插入 SelfAttention（增强全局建模能力）
    - 使用正弦余弦位置编码对时间步 t 做 embedding
    """
    def __init__(self, c_in=3, c_out=3, time_dim=256, device="cuda"):
        super().__init__()
        self.device = device
        self.time_dim = time_dim

        # 初始卷积：把输入通道映射到 64
        self.inc = DoubleConv(c_in, 64)

        # 三次下采样：64->128->256->256
        self.down1 = Down(64, 128)
        self.sa1 = SelfAttention(128, 32)  # 假设此处特征图大小 32x32（输入 64x64 的话确实如此）

        self.down2 = Down(128, 256)
        self.sa2 = SelfAttention(256, 16)

        self.down3 = Down(256, 256)
        self.sa3 = SelfAttention(256, 8)

        # bottleneck：进一步升维再降回 256
        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)

        # 三次上采样（注意这里 in_channels 的设定依赖于 skip concat 后的通道数）
        self.up1 = Up(512, 128)
        self.sa4 = SelfAttention(128, 16)

        self.up2 = Up(256, 64)
        self.sa5 = SelfAttention(64, 32)

        self.up3 = Up(128, 64)
        self.sa6 = SelfAttention(64, 64)

        # 输出层：1x1 卷积映射到 c_out
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

    def pos_encoding(self, t, channels):
        """
        正弦余弦位置编码（Transformer 常用写法）：
        输入 t 形状 [B, 1]，输出 [B, channels]
        """
        # inv_freq: [channels/2]，频率随维度指数变化
        inv_freq = 1.0 / (
                10000
                ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )

        # t.repeat(1, channels//2): [B, channels/2]
        # 与 inv_freq 做逐元素乘法得到不同频率的相位
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)

        # 拼接得到 [B, channels]
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, x, t):
        """
        x: [B, c_in, H, W]，通常 H=W=64
        t: [B] 的整数时间步（会被编码成 [B, time_dim]）
        """
        # t 变形为 [B, 1] 并转 float
        t = t.unsqueeze(-1).type(torch.float)

        # 时间步编码成向量 [B, time_dim]
        t = self.pos_encoding(t, self.time_dim)

        # Encoder
        x1 = self.inc(x)          # [B, 64, 64, 64]
        x2 = self.down1(x1, t)    # [B, 128, 32, 32]
        x2 = self.sa1(x2)

        x3 = self.down2(x2, t)    # [B, 256, 16, 16]
        x3 = self.sa2(x3)

        x4 = self.down3(x3, t)    # [B, 256, 8, 8]
        x4 = self.sa3(x4)

        # Bottleneck
        x4 = self.bot1(x4)        # [B, 512, 8, 8]
        x4 = self.bot2(x4)        # [B, 512, 8, 8]
        x4 = self.bot3(x4)        # [B, 256, 8, 8]

        # Decoder（带 skip connections）
        x = self.up1(x4, x3, t)   # 融合 8->16，并与 x3 concat
        x = self.sa4(x)

        x = self.up2(x, x2, t)    # 16->32
        x = self.sa5(x)

        x = self.up3(x, x1, t)    # 32->64
        x = self.sa6(x)

        # 输出：映射回 c_out 通道
        output = self.outc(x)
        return output


class UNet_conditional(nn.Module):
    """
    条件 U-Net：
    - 支持类别条件（num_classes 不为空时，用 nn.Embedding 把 label 映射到 time_dim）
    - 或者把 y 当作高维条件特征，使用 PCA_svd 压到 time_dim 再加到 t 上

    注意：这里条件注入方式是“加到时间嵌入上”，相当于把条件融进统一的 embedding 向量里。
    """
    def __init__(self, c_in=3, c_out=3, time_dim=256, num_classes=None, device="cuda"):
        super().__init__()
        self.device = device
        self.time_dim = time_dim

        # Encoder 与无条件版本类似
        self.inc = DoubleConv(c_in, 64)
        self.down1 = Down(64, 128)
        self.sa1 = SelfAttention(128, 32)
        self.down2 = Down(128, 256)
        self.sa2 = SelfAttention(256, 16)
        self.down3 = Down(256, 256)
        self.sa3 = SelfAttention(256, 8)

        # Bottleneck（这里少了 bot3，并且 decoder 通道配置也做了改动）
        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)

        # 原版 decoder 被注释，作者改成了另一套 up 配置（可能是为了匹配通道/更简化）
        # self.bot3 = DoubleConv(512, 256)
        #
        # self.up1 = Up(512, 128)
        # self.sa4 = SelfAttention(128, 16)
        # self.up2 = Up(256, 64)
        # self.sa5 = SelfAttention(64, 32)

        # 新的 decoder：注意 Up 的 in_channels/out_channels 组合与 skip concat 后通道有关
        self.up1 = Up(512, 256)
        self.sa4 = SelfAttention(256, 16)
        self.up2 = Up(256, 128)
        self.sa5 = SelfAttention(128, 32)

        self.up3 = Up(128, 64)
        self.sa6 = SelfAttention(64, 64)
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

        # 若提供 num_classes：建立 label embedding，用于 class-conditional
        if num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_dim)

    def pos_encoding(self, t, channels):
        """同 UNet.pos_encoding：时间步正弦余弦编码。"""
        inv_freq = 1.0 / (
                10000
                ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, x, t, y, label_only):
        """
        x: 图像/特征 [B, c_in, H, W]
        t: 时间步 [B]
        y: 条件信息：
           - 如果 label_only=True：y 应该是类别 id（LongTensor [B]）
           - 如果 label_only=False：y 应该是某种“特征矩阵”（但 PCA_svd 的期望形状通常是 [n, d]）
        label_only: bool，决定 y 用 embedding 还是 PCA

        ⚠️ 提醒：PCA_svd 内部强制 .cuda()，如果本模型在 CPU 上跑会报错。
        """
        # 编码时间步
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t, self.time_dim)

        # 注入条件：把条件向量加到时间 embedding 上
        if y is not None:
            if label_only:
                # 类别条件：y->[B, time_dim]
                y = self.label_emb(y)
                t += y
            else:
                # 特征条件：对 y 做 PCA 压缩到 time_dim，再加到 t
                # ⚠️ 这里 y 的形状必须能被 PCA_svd 正确处理
                y = PCA_svd(y, self.time_dim)
                t += y

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1, t)
        x2 = self.sa1(x2)
        x3 = self.down2(x2, t)
        x3 = self.sa2(x3)
        x4 = self.down3(x3, t)
        x4 = self.sa3(x4)

        # Bottleneck
        x4 = self.bot1(x4)
        x4 = self.bot2(x4)
        # x4 = self.bot3(x4)

        # Decoder
        x = self.up1(x4, x3, t)
        x = self.sa4(x)
        x = self.up2(x, x2, t)
        x = self.sa5(x)
        x = self.up3(x, x1, t)
        x = self.sa6(x)

        # 输出层
        output = self.outc(x)
        return output


class UNet_conditional_mnist(nn.Module):
    """
    另一个条件 U-Net 版本（看名字是给 MNIST 用的），但结构与 UNet_conditional 基本一模一样。
    目前这份代码里它与 UNet_conditional 没有实质差异（可能预留给 MNIST 的输入通道/尺寸改动）。
    """
    def __init__(self, c_in=3, c_out=3, time_dim=256, num_classes=None, device="cuda"):
        super().__init__()
        self.device = device
        self.time_dim = time_dim
        self.inc = DoubleConv(c_in, 64)
        self.down1 = Down(64, 128)
        self.sa1 = SelfAttention(128, 32)
        self.down2 = Down(128, 256)
        self.sa2 = SelfAttention(256, 16)
        self.down3 = Down(256, 256)
        self.sa3 = SelfAttention(256, 8)

        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)

        # 与 UNet_conditional 相同的 decoder 配置
        self.up1 = Up(512, 256)
        self.sa4 = SelfAttention(256, 16)
        self.up2 = Up(256, 128)
        self.sa5 = SelfAttention(128, 32)

        self.up3 = Up(128, 64)
        self.sa6 = SelfAttention(64, 64)
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

        if num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_dim)

    def pos_encoding(self, t, channels):
        """同上：时间步正弦余弦编码。"""
        inv_freq = 1.0 / (
                10000
                ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, x, t, y, label_only):
        """
        与 UNet_conditional.forward 相同：时间编码 + 条件注入 + U-Net 前向。
        """
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t, self.time_dim)

        if y is not None:
            if label_only:
                y = self.label_emb(y)
                t += y
            else:
                y = PCA_svd(y, self.time_dim)
                t += y

        x1 = self.inc(x)
        x2 = self.down1(x1, t)
        x2 = self.sa1(x2)
        x3 = self.down2(x2, t)
        x3 = self.sa2(x3)
        x4 = self.down3(x3, t)
        x4 = self.sa3(x4)

        x4 = self.bot1(x4)
        x4 = self.bot2(x4)

        x = self.up1(x4, x3, t)
        x = self.sa4(x)
        x = self.up2(x, x2, t)
        x = self.sa5(x)
        x = self.up3(x, x1, t)
        x = self.sa6(x)
        output = self.outc(x)
        return output


if __name__ == '__main__':
    # 入口：用于快速自测网络结构与输出形状

    # net = UNet(device="cpu")  # 无条件版本（注释掉了）
    net = UNet_conditional(num_classes=10, device="cpu")  # 条件版本：10 类，放在 CPU

    # 打印参数量（总参数个数）
    print(sum([p.numel() for p in net.parameters()]))

    # 构造一个假的输入 batch：B=3，3 通道，64x64
    x = torch.randn(3, 3, 64, 64)

    # 构造时间步张量 t：长度为 B，每个都是 500
    t = x.new_tensor([500] * x.shape[0]).long()

    # 构造类别标签 y：长度为 B，每个都是类别 1
    y = x.new_tensor([1] * x.shape[0]).long()

    # ⚠️ 这里会报错：UNet_conditional.forward 需要 (x, t, y, label_only)
    # 你需要显式传 label_only，比如 label_only=True 才能用 class embedding。
    print(net(x, t, y).shape)