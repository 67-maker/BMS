
from typing import Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv, DWConv



# ==============================================================================
# 1. ECA 高效通道注意力模块
# ==============================================================================
class ECA(nn.Module):
    """Efficient channel attention."""
    # 【中文说明】ECA 避免了 SE 块中先降维再升维的做法，直接用 1D 卷积在通道维度
    # 上捕捉跨通道依赖。核大小 k 根据通道数自适应计算，通道越多核越大。

    def __init__(self, channels: int, gamma: int = 2, bias: int = 1):
        super().__init__()
        # 自适应核大小：k = |log2(channels) + bias| / gamma，保证奇数
        k = int(abs((math.log2(max(channels, 2)) + bias) / gamma))
        k = k if k % 2 else k + 1
        self.pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化 → 每个通道一个标量
        # 1D 卷积在通道维度上做局部感知，输入为 (B, 1, C)
        self.conv = nn.Conv1d(1, 1, kernel_size=max(3, k), padding=max(3, k) // 2, bias=False)
        self.gate = nn.Sigmoid()  # 输出 0~1 的通道权重

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) → 全局池化 → (B, C, 1, 1) → 转置为 (B, 1, C) 供 Conv1d
        y = self.pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)  # 恢复为 (B, C, 1, 1)
        return x * self.gate(y)  # 通道权重逐元素乘


# ==============================================================================
# 2. FDDE 频率-方向细节增强模块
# ==============================================================================
class FDDE(nn.Module):
    """Frequency-direction detail enhancement.

    The high-frequency branch emphasizes fine cracks and sharp distress boundaries.
    The low-frequency branch keeps regional context for potholes and patching.
    """
    # 【中文说明】核心思想：裂纹是高频信号（锐利边缘），坑洞是低频信号（大面积区域）。
    # 用 AvgPool 做低通滤波器得到低频分量，原始减低频得高频分量。
    # 高频分支用水平/垂直方向性卷积捕捉裂纹走向，低频分支直接投影。
    # 最后通过一个自适应门控来加权混合，残差加回原特征。

    def __init__(self, channels: int):
        super().__init__()
        from ultralytics.nn.modules import Conv

        # 低通滤波（3×3 平均池化）
        self.low = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        # 方向性深度卷积：水平方向 (1,5) 和垂直方向 (5,1)，分组卷积保持通道独立
        self.dir_h = Conv(channels, channels, k=(1, 5), s=1, g=channels)
        self.dir_v = Conv(channels, channels, k=(5, 1), s=1, g=channels)
        self.high_proj = Conv(channels, channels, 1, 1)  # 高频分支 1×1 投影
        self.low_proj = Conv(channels, channels, 1, 1)   # 低频分支 1×1 投影
        self.mix = Conv(channels * 2, channels, 1, 1)    # 混合高频+低频 (拼接后维度×2)
        # 门控：基于高频特征生成权重，决定高频/低频的贡献比例
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.low(x)           # 低频分量
        high = x - low              # 高频分量 = 原始 - 低频
        # 高频分支：先水平+垂直方向卷积，再 1×1 投影
        high = self.high_proj(self.dir_h(high) + self.dir_v(high))
        low = self.low_proj(low)    # 低频分支：1×1 投影
        gate = self.gate(high)      # 门控权重 ∈ (0, 1)，基于高频特征计算
        # 加权混合后残差加回：高频*gate + 低频*(1-gate)
        return x + self.mix(torch.cat((high * gate, low * (1.0 - gate)), dim=1))


# ==============================================================================
# 3. MorphSparseMoE 形态感知稀疏专家混合模块
# ==============================================================================
class MorphSparseMoE(nn.Module):
    """Morphology-aware sparse expert block.

    Experts are specialized for line-like, region-like and context-heavy patterns.
    All four experts are evaluated for each input; a top-k router produces
    sample-level routing weights and applies the mask post-hoc, so the weight
    sparsity re-shapes the feature combination rather than saving computation.
    """
    # 【中文说明】4 个专家分别针对不同的形态模式：
    #   专家 0：水平方向线型（1×5 卷积）— 适合水平裂纹
    #   专家 1：垂直方向线型（5×1 卷积）— 适合垂直裂纹
    #   专家 2：各向同性（3×3 DWConv） — 适合任意方向的短线段
    #   专家 3：区域型（AvgPool + 1×1） — 适合坑洞、修补等大面积区域
    # 路由模块根据输入特征计算每个专家的权重；四个专家全部参与计算，
    # top-k 仅将非前 k 的权重置零后重归一化（不节省计算）。

    def __init__(self, channels: int, num_experts: int = 4, topk: int = 2):
        super().__init__()
        from ultralytics.nn.modules import Conv, DWConv

        self.topk = max(1, min(topk, num_experts))
        self.experts = nn.ModuleList(
            [
                # 专家 0：水平线型专家 — (1,5) 卷积捕获水平方向的细长结构
                nn.Sequential(Conv(channels, channels, k=(1, 5), s=1, g=channels), Conv(channels, channels, 1, 1)),
                # 专家 1：垂直线型专家 — (5,1) 卷积捕获垂直方向的细长结构
                nn.Sequential(Conv(channels, channels, k=(5, 1), s=1, g=channels), Conv(channels, channels, 1, 1)),
                # 专家 2：各向同性专家 — 3×3 DWConv 捕获任意方向的小型结构
                nn.Sequential(DWConv(channels, channels, 3, 1), Conv(channels, channels, 1, 1)),
                # 专家 3：区域专家 — AvgPool 捕获大面积上下文信息
                nn.Sequential(nn.AvgPool2d(3, 1, 1), Conv(channels, channels, 1, 1)),
            ]
        )
        # 路由网络：全局池化 → 展平 → MLP → 每个专家一个 logits
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(8, channels // 4)),
            nn.SiLU(),
            nn.Linear(max(8, channels // 4), num_experts),
        )
        self.proj = Conv(channels, channels, 1, 1)  # 输出投影

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)             # (B, num_experts) 路由 logits
        weights = F.softmax(logits, dim=1)  # softmax 归一化为概率分布
        # top-k 后置加权：仅将非 top-k 权重置零（所有专家仍被计算）
        if self.topk < weights.shape[1]:
            keep = torch.topk(weights, self.topk, dim=1).indices
            mask = torch.zeros_like(weights).scatter_(1, keep, 1.0)
            weights = weights * mask
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)  # 重新归一化

        # 加权累加各专家输出
        y = 0
        for i, expert in enumerate(self.experts):
            y = y + expert(x) * weights[:, i].view(-1, 1, 1, 1)
        return self.proj(y) + x  # 投影后残差连接


# ==============================================================================
# 4. BMSBottleneck 瓶颈模块（替换 C2f 中的标准 Bottleneck）
# ==============================================================================
class BMSBottleneck(nn.Module):
    """Bottleneck with frequency-direction enhancement and morphology experts."""
    # 【中文说明】与标准 C2f 中的 Bottleneck (Conv → Conv) 不同，这里的路径是：
    #   Conv → FDDE → MoE → Conv
    # FDDE 增强高频方向信息，MoE 根据形态动态选择专家，比标准 Bottleneck 更适配
    # 裂纹检测中多样化的形态模式。

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5):
        super().__init__()
        from ultralytics.nn.modules import Conv

        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)  # 入口压缩
        self.fdde = FDDE(c_)              # 频率-方向细节增强
        self.moe = MorphSparseMoE(c_)     # 形态感知稀疏专家
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)  # 出口恢复通道数
        self.add = shortcut and c1 == c2  # 残差条件

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 数据流：x → cv1 → FDDE → MoE → cv2 → (+x if residual)
        y = self.cv2(self.moe(self.fdde(self.cv1(x))))
        return x + y if self.add else y


# ==============================================================================
# 5. BMSC2f C2f 替换模块
# ==============================================================================
class BMSC2f(nn.Module):
    """C2f replacement: FDDE + morphology-aware sparse experts + ECA."""
    # 【中文说明】整体结构：
    #   输入 → cv1(1×1) → split 为两路 → 一路直接保留，另一路经过 n 个 BMSBottleneck 链式传递
    #   → 所有分支 concat → cv2(1×1) → ECA 通道注意力 → 输出
    # 与标准 C2f 的区别在于：
    #   1. 瓶颈模块替换为 BMSBottleneck（含 FDDE + MoE）
    #   2. 输出端加 ECA 通道注意力，进一步增强重要通道的响应

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__()
       

        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)  # 压缩为 2*self.c，后续 split 为两个 self.c
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # 拼接所有分支后恢复通道数
        # n 个 BMSBottleneck 串联
        self.m = nn.ModuleList(BMSBottleneck(self.c, self.c, shortcut, g, e=1.0) for _ in range(n))
        self.eca = ECA(c2)  # 输出端通道注意力

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # chunk(2, 1) 将特征分为两半，一半走瓶颈链，一半直接保留
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)  # 链式传递：每个瓶颈以上一个的输出为输入
        return self.eca(self.cv2(torch.cat(y, dim=1)))  # concat 所有分支 → cv2 → ECA

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        # 使用 split 而不是 chunk 的版本（确保按 self.c 精确分割）
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.eca(self.cv2(torch.cat(y, dim=1)))


# ==============================================================================
# 6. LightSPPFCSPC 轻量空间金字塔池化+CSP结构
# ==============================================================================
class LightSPPFCSPC(nn.Module):
    """Light SPPF-CSPC for larger receptive field with moderate parameters."""
    # 【中文说明】替换标准 SPPF，采用 CSP（跨阶段部分连接）结构：
    #   - 输入分为两路：y1 走 SPPF 路径，y2 走捷径
    #   - y1 路径：cv1 → cv3 → 堆叠 n 次 MaxPool(k×k) 并 concat → cv4
    #   - 堆叠 MaxPool 比并行不同尺寸池化更高效，感受野逐层扩大
    #   - 最后 y1 和 y2 concat → cv5 → ECA → 输出
    # 这种结构用较少的参数量获得了更大的感受野。

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        super().__init__()
        

        c_ = max(16, c1 // 2)  # CSP 中间通道数减半
        self.cv1 = Conv(c1, c_, 1, 1)   # CSP 分支 1 入口
        self.cv2 = Conv(c1, c_, 1, 1)   # CSP 分支 2（捷径）
        self.cv3 = Conv(c_, c_, 3, 1)   # 初始卷积
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)  # 重复使用的池化层
        self.cv4 = Conv(c_ * (n + 1), c_, 1, 1)  # 拼接 n+1 次池化结果
        self.cv5 = Conv(c_ * 2, c2, 1, 1)  # 两个 CSP 分支拼接后输出
        self.eca = ECA(c2)
        self.n = n  # 堆叠池化次数

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.cv3(self.cv1(x))  # CSP 主分支
        pools = [y1]
        for _ in range(self.n):
            pools.append(self.pool(pools[-1]))  # 每次对上一次池化结果再池化，感受野递增
        y1 = self.cv4(torch.cat(pools, dim=1))  # concat 所有尺度的池化结果
        y2 = self.cv2(x)  # CSP 捷径分支
        return self.eca(self.cv5(torch.cat((y1, y2), dim=1)))  # 两分支拼接 → 输出


# ==============================================================================
# 7. WIoU 损失函数（ Wise-IoU 风格）
# ==============================================================================
def wiou_loss(pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Wise-IoU style box loss with distance-aware dynamic focusing."""
    # 【中文说明】在标准 (1-IoU) 基础上加了一个动态聚焦权重 exp(d²/D²)：
    #   d = 预测框中心与目标框中心的距离
    #   D = 两框最小外接矩形的对角线长度
    # 中心偏离越大的样本，损失权重越大，促使模型优先修正偏差大的框。
    # detach() 确保权重不参与梯度回传，只影响损失的尺度。

    from ultralytics.utils.metrics import bbox_iou

    iou = bbox_iou(pred_bboxes, target_bboxes, xywh=False, CIoU=False).clamp(0, 1)
    p_center = (pred_bboxes[:, :2] + pred_bboxes[:, 2:]) / 2  # 预测框中心
    t_center = (target_bboxes[:, :2] + target_bboxes[:, 2:]) / 2  # 目标框中心
    center_dist = ((p_center - t_center) ** 2).sum(dim=1, keepdim=True)  # 中心距离平方
    # 最小外接矩形的对角线平方
    lt = torch.minimum(pred_bboxes[:, :2], target_bboxes[:, :2])
    rb = torch.maximum(pred_bboxes[:, 2:], target_bboxes[:, 2:])
    diag = ((rb - lt).clamp_min(eps) ** 2).sum(dim=1, keepdim=True).clamp_min(eps)
    return (1.0 - iou) * torch.exp(center_dist.detach() / diag.detach())


# ==============================================================================
# 8. 框形态一致性损失
# ==============================================================================
def box_morphology_loss(pred_bboxes: torch.Tensor, target_bboxes: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Box-only morphology consistency for elongated and regional defects."""
    # 【中文说明】在 log 空间约束预测框与目标框的长宽比和面积一致性：
    #   - 长宽比损失：|log(w_p/h_p) - log(w_t/h_t)|，对细长裂纹尤其重要
    #   - 面积损失：|log(sqrt(w_p*h_p)) - log(sqrt(w_t*h_t))|，约束尺度
    # log 空间使大/小框的偏差被均衡处理，避免大框主导梯度。

    p_wh = (pred_bboxes[:, 2:] - pred_bboxes[:, :2]).clamp_min(eps)  # 预测框宽高
    t_wh = (target_bboxes[:, 2:] - target_bboxes[:, :2]).clamp_min(eps)  # 目标框宽高
    # 长宽比：log(w/h) 的绝对值，越大表示越细长
    p_aspect = torch.log(p_wh[:, 0:1] / p_wh[:, 1:2]).abs()
    t_aspect = torch.log(t_wh[:, 0:1] / t_wh[:, 1:2]).abs()
    # 面积：log(sqrt(w*h)) 等价于 0.5*log(w*h)
    p_area = torch.log((p_wh[:, 0:1] * p_wh[:, 1:2]).sqrt())
    t_area = torch.log((t_wh[:, 0:1] * t_wh[:, 1:2]).sqrt())
    aspect = F.smooth_l1_loss(p_aspect, t_aspect, reduction="none")
    area = F.smooth_l1_loss(p_area, t_area, reduction="none")
    return aspect + 0.5 * area  # 长宽比损失 + 0.5×面积损失


# ==============================================================================
# 9. 猴子补丁：替换 Ultralytics 的 C2f/SPPF 和 BboxLoss
# ==============================================================================
def patch_ultralytics(use_wiou=True, morph_gain=0.15, crack_class_ids=None):
    """Register model blocks and box-only morphology loss."""
    # 【中文说明】通过猴子补丁把自定义模块注册到 ultralytics 的模块注册表中，
    # 这样 YAML 中的 "C2f" 和 "SPPF" 就会使用我们的 BMSC2f 和 LightSPPFCSPC。
    # 同时替换 BboxLoss.forward 以使用 WIoU + 形态损失。
    
    import ultralytics.nn.modules as modules
    import ultralytics.nn.tasks as tasks

    # 注册自定义模块：YAML 解析时 "C2f" → BMSC2f, "SPPF" → LightSPPFCSPC
    tasks.C2f = BMSC2f
    tasks.SPPF = LightSPPFCSPC
    modules.C2f = BMSC2f
    modules.SPPF = LightSPPFCSPC

    if not use_wiou and morph_gain <= 0:
        return  # 不需要替换损失函数

    from ultralytics.utils.loss import BboxLoss
    from ultralytics.utils.tal import bbox2dist

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        imgsz=None,
        stride=None,
    ):
        # 提取正样本（foreground mask）
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        pred_fg = pred_bboxes[fg_mask]
        target_fg = target_bboxes[fg_mask]

        # 框损失：WIoU 或 CIoU
        if use_wiou:
            loss_box = wiou_loss(pred_fg, target_fg)
        else:
            from ultralytics.utils.metrics import bbox_iou
            loss_box = 1.0 - bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True)

        # 形态一致性损失（可选）
        if morph_gain > 0:
            morph_loss = box_morphology_loss(pred_fg, target_fg)
            # 如果指定了裂纹类别 id，只对裂纹类别加权形态损失
            if crack_class_ids:
                ids = [i for i in sorted(crack_class_ids) if i < target_scores.shape[-1]]
                if ids:
                    crack_weight = target_scores[..., ids].sum(-1)[fg_mask].unsqueeze(-1).clamp(0.0, 1.0)
                    morph_loss = morph_loss * crack_weight  # 裂纹置信度越高，形态损失权重越大
            loss_box = loss_box + morph_gain * morph_loss
        loss_iou = (loss_box * weight).sum() / target_scores_sum

        # DFL（分布焦点损失）部分
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist_norm = pred_dist * stride
            pred_dist_norm[..., 0::2] /= imgsz[1]
            pred_dist_norm[..., 1::2] /= imgsz[0]
            loss_dfl = F.l1_loss(pred_dist_norm[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True)
            loss_dfl = (loss_dfl * weight).sum() / target_scores_sum
        return loss_iou, loss_dfl

    # 替换 BboxLoss.forward
    BboxLoss.forward = forward