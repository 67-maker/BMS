"""Box-MorphoCrackYOLO for box-only pavement distress detection.

The implementation follows the proposed framework:
1. FDDE: frequency-direction detail enhancement for crack-like high-frequency cues.
2. Morphology-aware sparse experts inside C2f blocks.
3. ECA channel attention and a lightweight SPPF-CSPC block.
4. WIoU + box morphology consistency loss, requiring only YOLO boxes.
5. Context-aware confidence calibration and topology-guided box fusion at inference.

No segmentation masks are required.

【模块级中文说明：五大核心设计】
1. FDDE（频率-方向细节增强）：将特征图分解为高频/低频分支，高频分支用方向性卷积强化裂纹边缘，低频分支保留坑洞等区域上下文，再通过门控机制融合。
2. MoE（形态感知稀疏专家）：在 C2f 模块内部嵌入多个形态专家（水平线、垂直线、各向同性、区域），路由模块为每个输入计算全部四个专家，并以 top-k 权重做后置加权（掩码重归一化），用于改变有效特征组合而非降低计算量。
3. ECA（高效通道注意力）：无需维度降升的 1D 卷积通道注意力，自适应核大小，计算开销极小。
4. WIoU + 形态一致性损失：基于中心距离的动态聚焦权重替换标准 CIoU，另加长宽比和对数面积一致性损失，专门适配细长裂纹和区域型病害。
5. 后处理：置信度校准（结合局部梯度密度和框形状）+ 拓扑引导的并查集框融合，减少裂纹碎片的重复检测。

Examples:
    python -B bms_yolo.py --mode info
    python -B bms_yolo.py --mode analyze
    python -B bms_yolo.py --mode train --epochs 100 --imgsz 640 --batch 8
    python -B bms_yolo.py --mode predict --weights runs/detect/bms_yolo_crack/weights/best.pt --source ../dataset/crack2/images/test
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from ultralytics.nn.modules import Conv

import os
SWANLAB_API_KEY = os.environ.get("SWANLAB_API_KEY", "")
os.environ["SWANLAB_API_KEY"] = SWANLAB_API_KEY
os.environ["WANDB_DISABLED"] = "true"

import swanlab
#swanlab.init(
# project="crack_detection",
# experiment_name="BMS-YOLO_6class_train"
#)



from custom_modules import (
    ECA, FDDE, MorphSparseMoE, BMSBottleneck, BMSC2f,
    LightSPPFCSPC, wiou_loss, box_morphology_loss, patch_ultralytics
)
# ==============================================================================
# 10. 模型 YAML 生成
# ==============================================================================
def write_model_yaml(path: Path, nc: int) -> Path:
    """Write BMS-YOLO model YAML. C2f and SPPF are patched at runtime."""
    # 【中文说明】YAML 中仍然写 "C2f" 和 "SPPF"，因为运行时 patch_ultralytics() 已经
    # 把这两个名字映射到了 BMSC2f 和 LightSPPFCSPC。这样 YAML 文件保持兼容 Ultralytics 格式。

    text = f"""# BMS-YOLO: Box-supervised Morphology-aware Sparse YOLO
nc: {nc}
scales:
  n: [0.33, 0.25, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 3, C2f, [128, True]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 6, C2f, [256, True]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 6, C2f, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 3, C2f, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]]

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 3, C2f, [512]]

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 3, C2f, [256]]

  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 12], 1, Concat, [1]]
  - [-1, 3, C2f, [512]]

  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 9], 1, Concat, [1]]
  - [-1, 3, C2f, [1024]]

  - [[15, 18, 21], 1, Detect, [nc]]
"""
    path.write_text(text, encoding="utf-8")
    return path


# ==============================================================================
# 11. 数据 YAML 生成和加载
# ==============================================================================
def write_data_yaml(path: Path, dataset_root: Path, names: list[str]) -> Path:
    """Write a local absolute data yaml because the downloaded yaml may contain a stale path."""

    text = f"""path: {dataset_root.as_posix()}
train: images/train
val: images/val
test: images/test
nc: {len(names)}
names: {names}
"""
    path.write_text(text, encoding="utf-8")
    return path


def write_resolved_data_yaml(source_yaml: Path, dataset_root: Path, names: list[str], output_path: Path) -> Path:
    """Write a non-destructive runtime data.yaml with the resolved local root."""
    # 【中文说明】不修改原始 data.yaml，生成一个解析了绝对路径的运行时副本。

    source = {}
    if source_yaml.exists():
        with source_yaml.open("r", encoding="utf-8") as f:
            source = yaml.safe_load(f) or {}
    data = {
        "path": dataset_root.as_posix(),
        "train": source.get("train", "images/train"),
        "val": source.get("val", "images/val"),
        "nc": len(names),
        "names": names,
    }
    if source.get("test"):
        data["test"] = source["test"]
    elif (dataset_root / "images" / "test").exists():
        data["test"] = "images/test"
    output_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return output_path


def load_dataset_config(data_yaml: Path, fallback_names: list[str], preferred_root: Path | None = None) -> tuple[Path, list[str], int]:
    """Read dataset root and class names from an Ultralytics data.yaml."""

    with data_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    raw_names = data.get("names", fallback_names)
    if isinstance(raw_names, dict):
        names = [raw_names[k] for k in sorted(raw_names, key=lambda x: int(x))]
    else:
        names = list(raw_names)

    nc = int(data.get("nc", len(names)))
    if len(names) != nc:
        raise ValueError(f"{data_yaml} has nc={nc}, but names contains {len(names)} entries")

    # 优先使用指定的数据集根目录，否则从 YAML 解析
    if preferred_root is not None and (preferred_root / "images").exists():
        dataset_root = preferred_root.resolve()
    else:
        raw_root = data.get("path", data_yaml.parent)
        dataset_root = Path(raw_root)
        if not dataset_root.is_absolute():
            dataset_root = (data_yaml.parent / dataset_root).resolve()
        if not dataset_root.exists() and (data_yaml.parent / "images").exists():
            dataset_root = data_yaml.parent.resolve()
    return dataset_root, names, nc


# ==============================================================================
# 12. 基于关键词推断裂纹类别 ID
# ==============================================================================
def infer_crack_class_ids(names: list[str]) -> set[int]:
    """Infer line-like crack categories from dataset names.

    RDD-style labels use D00/D10/D20 for cracks and D40 for potholes. Repair and
    patching are regional defects, so they should not use crack topology rules.
    """
    # 【中文说明】根据类别名称中的关键词判断哪些是"线型裂纹"类别。
    # 包含 "crack"、"裂"、"d00"、"d10"、"d20" 的归为裂纹类。
    # 包含 "repair"、"patch"、"pothole"、"d40"、"坑"、"修补" 的排除（这些是区域型病害）。
    # 裂纹类检测框在后续的后处理中会使用拓扑融合和置信度校准。

    crack_ids: set[int] = set()
    include_tokens = ("crack", "裂", "d00", "d10", "d20")
    exclude_tokens = ("repair", "patch", "pothole", "d40", "坑", "修补")
    for i, name in enumerate(names):
        text = str(name).lower().replace("_", " ").replace("-", " ")
        if any(token in text for token in exclude_tokens):  # 先排除区域型病害
            continue
        if any(token in text for token in include_tokens):  # 再匹配裂纹关键词
            crack_ids.add(i)
    return crack_ids


def configure_dataset_context(
    data_yaml: Path,
    rewrite: bool,
    dataset_root: Path,
    fallback_names: list[str],
) -> tuple[Path, list[str], int, set[int]]:
    """Load dataset metadata without overwriting a user-provided data.yaml."""

    if rewrite or not data_yaml.exists():
        write_data_yaml(data_yaml, dataset_root, fallback_names)

    dataset_root, names, nc = load_dataset_config(data_yaml, fallback_names, preferred_root=dataset_root)
    crack_class_ids = infer_crack_class_ids(names)
    print(f"dataset: {dataset_root}")
    print(f"classes({nc}): {names}")
    print(f"crack class ids for topology/calibration: {sorted(crack_class_ids)}")
    return dataset_root, names, nc, crack_class_ids


# ==============================================================================
# 13. 构建模型和干运行
# ==============================================================================
def build_model(model_yaml: Path, nc: int, use_wiou: bool, morph_gain: float, crack_class_ids: set[int]):
    # 【中文说明】先打猴子补丁注册自定义模块和损失函数，再创建 YOLO 模型。
    patch_ultralytics(use_wiou=use_wiou, morph_gain=morph_gain, crack_class_ids=crack_class_ids)
    if not model_yaml.exists():
        write_model_yaml(model_yaml, nc=nc)
    from ultralytics import YOLO

    return YOLO(str(model_yaml), task="detect")


def run_dry_forward(model: Any) -> None:
    # 【中文说明】用零输入做前向传播，验证模型结构是否正确（不会报错即成功）。
    model.model.eval()
    with torch.no_grad():
        y = model.model(torch.zeros(1, 3, 128, 128))

    def shapes(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return tuple(obj.shape)
        if isinstance(obj, (list, tuple)):
            return [shapes(v) for v in obj]
        if isinstance(obj, dict):
            return {k: shapes(v) for k, v in obj.items()}
        return type(obj).__name__

    print(f"dry forward ok: {shapes(y)}")


# ==============================================================================
# 14. 数据集形态统计
# ==============================================================================
def analyze_dataset(dataset_root: Path, names: list[str]) -> None:
    """Print box-only morphology statistics for writing experiments and priors."""
    # 【中文说明】遍历所有标注文件，统计每个类别的框宽高、面积、长宽比的分布（10%、50%、90% 分位数）。
    # 用于分析数据集中裂纹和坑洞的形态先验，指导模型设计。

    labels_root = dataset_root / "labels"
    stats: dict[int, list[tuple[float, float, float, float]]] = {i: [] for i in range(len(names))}
    split_counts = {}
    for split in ("train", "val", "test"):
        img_dir = dataset_root / "images" / split
        lab_dir = dataset_root / "labels" / split
        split_counts[split] = (len(list(img_dir.glob("*.*"))) if img_dir.exists() else 0, len(list(lab_dir.glob("*.txt"))) if lab_dir.exists() else 0)
    for txt in labels_root.rglob("*.txt"):
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            w, h = float(parts[3]), float(parts[4])
            # 记录：(w, h, area, aspect_ratio)
            stats.setdefault(cls, []).append((w, h, w * h, max(w / max(h, 1e-6), h / max(w, 1e-6))))

    print("splits:", split_counts)
    for cls_id, vals in stats.items():
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float32)
        q = np.quantile(arr, [0.1, 0.5, 0.9], axis=0)
        name = names[cls_id] if cls_id < len(names) else str(cls_id)
        print(
            f"{cls_id} {name}: boxes={len(vals)}, "
            f"area_p50={q[1, 2]:.4f}, aspect_p50={q[1, 3]:.2f}, aspect_p90={q[2, 3]:.2f}"
        )


# ==============================================================================
# 15. 检测框数据和置信度校准
# ==============================================================================
@dataclass
class DetBox:
    xyxy: np.ndarray
    conf: float
    cls: int


def crop_edge_score(image: np.ndarray, box: np.ndarray) -> float:
    """Cheap morphology credibility score from local gradients inside a box."""
    # 【中文说明】计算框内局部梯度的统计量作为"形态可信度"分数：
    #   - density：超过 75 分位阈值的高梯度像素比例，反映框内边缘密度
    #   - contrast：平均梯度强度（归一化），反映框内容对比度
    #   - 最终分数 = 0.6 × density×4 + 0.4 × contrast，裁剪到 [0, 1]
    # 用于后续置信度校准：框内有明显纹理/边缘则提升置信度，空白区域则降低。

    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.clip(box.astype(int), [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = image[y1:y2, x1:x2]
    gray = crop.mean(axis=2).astype(np.float32) if crop.ndim == 3 else crop.astype(np.float32)
    if min(gray.shape[:2]) < 3:
        return 0.0
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))  # 水平梯度
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))  # 垂直梯度
    mag = gx + gy  # 梯度幅度
    threshold = max(8.0, float(np.percentile(mag, 75)))  # 自适应阈值
    density = float((mag > threshold).mean())  # 高梯度像素占比
    contrast = float(np.clip(mag.mean() / 48.0, 0, 1))  # 归一化平均对比度
    return float(np.clip(0.6 * density * 4.0 + 0.4 * contrast, 0.0, 1.0))


def calibrate_confidence(boxes: list[DetBox], image: np.ndarray, crack_class_ids: set[int]) -> list[DetBox]:
    """Context-aware confidence calibration using box shape and local detail."""
    # 【中文说明】根据框的形状特征和局部图像细节调整置信度：
    #   - 裂纹类：细长的框（高 aspect ratio）获得更高 shape_score，factor = 0.75 + 0.35×edge + 0.15×shape
    #   - 非裂纹类：紧凑的框（低 aspect ratio）获得更高 compact 分，factor = 0.85 + 0.25×compact + 0.15×edge
    # 最终 conf = original_conf × factor，裁剪到 [0.001, 0.999]

    calibrated = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        aspect = max(bw / bh, bh / bw)  # 长宽比（≥1）
        edge = crop_edge_score(image, b.xyxy)  # 局部边缘密度分数
        if b.cls in crack_class_ids:
            # 裂纹：细长形状加分（log(aspect)/log(12) 归一化）
            shape_score = np.clip(math.log1p(aspect) / math.log(12.0), 0.35, 1.25)
            factor = 0.75 + 0.35 * edge + 0.15 * shape_score
        else:
            # 非裂纹（坑洞等）：紧凑形状加分
            compact = np.clip(1.5 / max(aspect, 1.0), 0.55, 1.0)
            factor = 0.85 + 0.25 * compact + 0.15 * edge
        calibrated.append(DetBox(b.xyxy.copy(), float(np.clip(b.conf * factor, 0.001, 0.999)), b.cls))
    return calibrated


# ==============================================================================
# 16. IoU 和拓扑融合（并查集）
# ==============================================================================
def iou(a: np.ndarray, b: np.ndarray) -> float:
    # 标准 IoU 计算
    lt = np.maximum(a[:2], b[:2])
    rb = np.minimum(a[2:], b[2:])
    wh = np.maximum(rb - lt, 0)
    inter = wh[0] * wh[1]
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / max(area_a + area_b - inter, 1e-6))


def topology_related(a: DetBox, b: DetBox, image_diag: float, crack_class_ids: set[int]) -> bool:
    """Decide whether two boxes likely describe the same crack topology."""
    # 【中文说明】判断两个检测框是否属于同一条裂纹的片段：
    #   1. 类别不同 → 不相关
    #   2. 非裂纹类 → 用 IoU > 0.35 判断（标准 NMS 阈值）
    #   3. 裂纹类 → IoU > 0.12 即认为相关（阈值更低，容忍碎片重叠小）
    #   4. 否则：方向相同（都是水平或都是垂直）+ 中心距离 < 阈值 → 相关

    if a.cls != b.cls:
        return False
    if a.cls not in crack_class_ids:
        return iou(a.xyxy, b.xyxy) > 0.35  # 非裂纹：标准 IoU 阈值
    if iou(a.xyxy, b.xyxy) > 0.12:
        return True  # 裂纹：低 IoU 阈值

    ca = (a.xyxy[:2] + a.xyxy[2:]) / 2  # 框中心
    cb = (b.xyxy[:2] + b.xyxy[2:]) / 2
    wa, ha = a.xyxy[2] - a.xyxy[0], a.xyxy[3] - a.xyxy[1]
    wb, hb = b.xyxy[2] - b.xyxy[0], b.xyxy[3] - b.xyxy[1]
    dir_a = 0 if wa >= ha else 1  # 0=水平方向，1=垂直方向
    dir_b = 0 if wb >= hb else 1
    dist = float(np.linalg.norm(ca - cb))  # 中心距离
    max_len = max(wa, ha, wb, hb)  # 最大边长
    same_direction = dir_a == dir_b or a.cls == 0  # 方向相同或类别 0 宽容处理
    close = dist < max(32.0, 0.08 * image_diag, 0.65 * max_len)  # 距离阈值
    return same_direction and close


def fuse_component(component: list[DetBox]) -> DetBox:
    # 【中文说明】将一个连通分量（多个相关检测框）融合为单个框：
    #   - 位置：35% 加权平均 + 65% 边界包络（对长 discontinuous 裂纹，包络更合理）
    #   - 置信度：均值 + 0.05×log1p(框数)，多框融合后略提升置信度
    #   - 类别：取第一个框的类别
    weights = np.array([b.conf for b in component], dtype=np.float32)
    weights = weights / max(float(weights.sum()), 1e-6)
    xyxy = np.stack([b.xyxy for b in component], axis=0)
    # 加权坐标 + 边界包络的混合
    weighted = (xyxy * weights[:, None]).sum(axis=0)
    envelope = np.array([xyxy[:, 0].min(), xyxy[:, 1].min(), xyxy[:, 2].max(), xyxy[:, 3].max()], dtype=np.float32)
    fused_xyxy = 0.35 * weighted + 0.65 * envelope
    conf = float(np.clip(np.mean([b.conf for b in component]) + 0.05 * math.log1p(len(component)), 0.001, 0.999))
    return DetBox(fused_xyxy, conf, component[0].cls)


def topology_fuse(boxes: list[DetBox], image_shape: tuple[int, int], crack_class_ids: set[int]) -> list[DetBox]:
    """Topology-guided box fusion for fragmented cracks."""
    # 【中文说明】使用 Union-Find（并查集）算法进行拓扑引导的框融合：
    #   1. 初始化：每个框一个独立集合
    #   2. 两两比较：如果 topology_related 返回 True，则 union 合并集合
    #   3. 按根节点分组，每组调用 fuse_component 融合为一个框
    # 将同一条裂纹的碎片检测框合并为统一的检测框，减少重复检测。

    if not boxes:
        return []
    n = len(boxes)
    parent = list(range(n))  # 并查集 parent 数组
    image_diag = float(math.hypot(image_shape[0], image_shape[1]))  # 图像对角线长度

    def find(x: int) -> int:
        # 带路径压缩的 find
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        # 合并两个集合
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 两两判断，相关的合并到同一集合
    for i in range(n):
        for j in range(i + 1, n):
            if topology_related(boxes[i], boxes[j], image_diag, crack_class_ids):
                union(i, j)

    # 按根节点分组
    comps: dict[int, list[DetBox]] = {}
    for i, box in enumerate(boxes):
        comps.setdefault(find(i), []).append(box)
    # 每组融合为一个框（单个框直接保留）
    return [fuse_component(c) if len(c) > 1 else c[0] for c in comps.values()]


# ==============================================================================
# 17. 可视化和推理管道
# ==============================================================================
def draw_boxes(image: Image.Image, boxes: list[DetBox], names: list[str], save_path: Path) -> None:
    # 【中文说明】在图像上绘制检测框和标签，保存为文件。
    draw = ImageDraw.Draw(image)
    colors = [(230, 57, 70), (29, 53, 87), (42, 157, 143), (245, 166, 35), (131, 56, 236)]
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    for b in boxes:
        color = colors[b.cls % len(colors)]
        x1, y1, x2, y2 = [float(v) for v in b.xyxy]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = f"{names[b.cls] if b.cls < len(names) else b.cls} {b.conf:.2f}"
        _, _, tw, th = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle((x1, max(0, y1 - th - 4), x1 + tw + 4, y1), fill=color)
        draw.text((x1 + 2, max(0, y1 - th - 3)), label, fill=(255, 255, 255), font=font)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path)


def run_predict_with_fusion(args: argparse.Namespace, crack_class_ids: set[int]) -> None:
    """Predict with YOLO and save topology-fused visualizations and JSON labels."""
    # 【中文说明】完整的推理后处理管道：
    #   1. 猴子补丁 + 加载模型
    #   2. 模型预测 → 提取 boxes/conf/cls
    #   3. calibrate_confidence：根据形状和局部细节校准置信度
    #   4. topology_fuse：并查集融合碎片裂纹框
    #   5. draw_boxes：可视化保存
    #   6. 同时保存 JSON 格式的检测标签

    patch_ultralytics(use_wiou=not args.no_wiou, morph_gain=args.morph_gain, crack_class_ids=crack_class_ids)
    from ultralytics import YOLO

    model = YOLO(args.weights, task="detect")
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device or None,
        save=True,
        project=args.project,
        name=args.name,
    )
    if not args.topology_fuse:
        return  # 跳过拓扑融合

    out_dir = Path(args.project) / f"{args.name}_topofuse"
    json_dir = out_dir / "labels_json"
    names = [model.names[i] for i in range(len(model.names))]
    for result in results:
        image_path = Path(result.path)
        image = Image.open(image_path).convert("RGB")
        arr = np.asarray(image)
        dets = []
        if result.boxes is not None and len(result.boxes):
            xyxy = result.boxes.xyxy.cpu().numpy()
            conf = result.boxes.conf.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy().astype(int)
            dets = [DetBox(xyxy[i], float(conf[i]), int(cls[i])) for i in range(len(cls))]
        # 校准 + 融合
        fused = topology_fuse(calibrate_confidence(dets, arr, crack_class_ids), arr.shape[:2], crack_class_ids)
        # 保存可视化
        draw_boxes(image, fused, names, out_dir / image_path.name)
        # 保存 JSON 标签
        payload = [
            {"class_id": b.cls, "class_name": names[b.cls] if b.cls < len(names) else str(b.cls), "confidence": b.conf, "xyxy": b.xyxy.tolist()}
            for b in fused
        ]
        json_dir.mkdir(parents=True, exist_ok=True)
        (json_dir / f"{image_path.stem}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"topology-fused predictions saved to: {out_dir}")


# ==============================================================================
# 18. 参数解析和主入口
# ==============================================================================
def parse_args() -> argparse.Namespace:
    # 【中文说明】解析命令行参数，关键参数：
    #   --mode：运行模式（info/analyze/train/val/predict/export）
    #   --morph-gain：形态一致性损失的权重系数（默认 0.02）
    #   --no-wiou：禁用 WIoU，回退到 CIoU
    #   --no-topology-fuse：禁用拓扑融合后处理
    #   --cos-lr：使用余弦退火学习率调度
    #   --fraction：训练数据比例，用于快速调试
    script_dir = Path(__file__).resolve()
    # 本地真实数据集路径
    local_dataset = r"D:\two idea\dataset\UAV-PDD2023"
    fallback_names = ["D10", "D00", "D20", "Repair", "D40", "Block crack"]
    parser = argparse.ArgumentParser(description="BMS-YOLO for box-only crack and pavement distress detection")
    parser.add_argument("--mode", choices=("info", "analyze", "train", "val", "predict", "export"), default="train")
    # 修复1 dataset-root 默认本地路径
    parser.add_argument("--dataset-root", type=str, default=local_dataset)
    # 修复2 data 临时yaml放脚本文件夹
    parser.add_argument("--data", type=str, default=str(script_dir.parent / "data_runtime.yaml"))
    # 修复3 active-data-yaml 放脚本文件夹
    parser.add_argument("--active-data-yaml", type=str, default=str(script_dir.parent / "active_runtime.yaml"))
    parser.add_argument("--model-yaml", type=str, default=str(script_dir.parent / "bms_yolov8n_crack.yaml"))
    parser.add_argument("--weights", type=str, default="", help="Weights for val/predict/export")
    parser.add_argument("--pretrained", type=str, default="../yolo_model/yolov8n.pt")
    parser.add_argument("--source", type=str, default=str(Path(local_dataset) / "images" / "val"))
    parser.add_argument("--class-names", nargs="+", default=fallback_names, help="Fallback class names if --data is missing")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--fraction", type=float, default=1.0, help="Training data fraction for quick ablations/debugging")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--project", type=str, default=str(script_dir.parent / "runs" / "detect"))
    parser.add_argument("--name", type=str, default="bms_yolo_crack")
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.003)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=5.0)
    parser.add_argument("--patience", type=int, default=80)
    #parser.add_argument("--cls-pw", type=float, default=0.25, help="Class reweighting power; lower is more stable for rare classes")
    parser.add_argument("--mosaic", type=float, default=0.6)
    parser.add_argument("--close-mosaic", type=int, default=30)
    parser.add_argument("--mixup", type=float, default=0.05)
    parser.add_argument("--scale", type=float, default=0.4)
    parser.add_argument("--cos-lr", action="store_true", default=True)
    parser.add_argument("--no-cos-lr", dest="cos_lr", action="store_false")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--morph-gain", type=float, default=0.02)
    parser.add_argument("--rewrite-data-yaml", action="store_true", help="Rewrite --data from --dataset-root; off by default to avoid clobbering datasets")
    parser.add_argument("--no-wiou", action="store_true")
    parser.add_argument("--no-topology-fuse", dest="topology_fuse", action="store_false")
    parser.set_defaults(topology_fuse=True)
    return parser.parse_args()


def main() -> None:
    # 【中文说明】主入口：根据 --mode 分发到不同执行路径。
    #   analyze → 数据集形态统计
    #   predict → 推理 + 拓扑融合后处理
    #   export  → 模型导出（ONNX/TensorRT 等）
    #   info    → 打印模型信息 + 干运行
    #   val     → 验证集评估
    #   train   → 加载预训练权重 → 训练
    args = parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    data_yaml = Path(args.data).resolve()
    active_data_yaml_path = Path(args.active_data_yaml).resolve()
    model_yaml = Path(args.model_yaml).resolve()

    dataset_root, names, nc, crack_class_ids = configure_dataset_context(
        data_yaml,
        args.rewrite_data_yaml,
        dataset_root,
        args.class_names,
    )
    active_data_yaml = write_resolved_data_yaml(data_yaml, dataset_root, names, active_data_yaml_path)

    if args.mode == "analyze":
        analyze_dataset(dataset_root, names)
        return

    if not model_yaml.exists():
        write_model_yaml(model_yaml, nc=nc)

    if args.mode == "predict":
        if not args.weights:
            raise SystemExit("--weights is required for predict")
        run_predict_with_fusion(args, crack_class_ids)
        return

    if args.mode == "export":
        if not args.weights:
            raise SystemExit("--weights is required for export")
        patch_ultralytics(use_wiou=not args.no_wiou, morph_gain=args.morph_gain, crack_class_ids=crack_class_ids)
        from ultralytics import YOLO

        YOLO(args.weights, task="detect").export(imgsz=args.imgsz)
        return

    model = build_model(model_yaml, nc=nc, use_wiou=not args.no_wiou, morph_gain=args.morph_gain, crack_class_ids=crack_class_ids)
    if args.mode == "info":
        model.info(detailed=False)
        run_dry_forward(model)
        return

    if args.mode == "val":
        if not args.weights:
            raise SystemExit("--weights is required for val")
        patch_ultralytics(use_wiou=not args.no_wiou, morph_gain=args.morph_gain, crack_class_ids=crack_class_ids)
        from ultralytics import YOLO

        YOLO(args.weights, task="detect").val(data=str(active_data_yaml), imgsz=args.imgsz, batch=args.batch, device=args.device or None)
        return

    # 训练模式：尝试加载预训练权重
    if args.pretrained:
        try:
            model.load(args.pretrained)
            print(f"loaded pretrained weights: {args.pretrained}")
        except Exception as exc:
            print(f"warning: could not load pretrained weights {args.pretrained!r}: {exc}")

    # ===================== 新增SwanLab代码开始 =====================
    # 仅在训练模式初始化SwanLab
    swanlab.init(
        project="pavement_crack_detection",
        experiment_name=args.name,
        config=vars(args), # 自动保存所有训练超参
        reinit=True
    )

    # 每轮epoch结束上传指标
    def on_train_epoch_end(trainer):
        metrics = trainer.metrics
        swanlab.log({
            "train/box_loss": metrics.get("train/box_loss", 0),
            "train/cls_loss": metrics.get("train/cls_loss", 0),
            "train/dfl_loss": metrics.get("train/dfl_loss", 0),
            "val/mAP50": metrics.get("metrics/mAP50(B)", 0),
            "val/mAP50-95": metrics.get("metrics/mAP50-95(B)", 0),
            "val/precision": metrics.get("metrics/precision(B)", 0),
            "val/recall": metrics.get("metrics/recall(B)", 0),
            "learning_rate": trainer.lr
        }, step=trainer.epoch + 1)

    # 训练结束，记录最优指标+上传权重+关闭实验
    def on_train_finish(trainer):
        best_metric = trainer.metrics
        swanlab.log({
            "best/mAP50": best_metric.get("metrics/mAP50(B)", 0),
            "best/mAP50-95": best_metric.get("metrics/mAP50-95(B)", 0),
            "best/precision": best_metric.get("metrics/precision(B)", 0),
            "best/recall": best_metric.get("metrics/recall(B)", 0),
        })
        best_pt = trainer.save_dir / "weights" / "best.pt"
        if best_pt.exists():
            swanlab.log_artifact(str(best_pt), name="best_model", type="model")
        swanlab.finish()

    # 绑定回调
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_train_end", on_train_finish)
    # ===================== 新增SwanLab代码结束 =====================

    # 启动训练
    model.train(
        data=str(active_data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device or None,
        project=args.project,
        name=args.name,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=args.cos_lr,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        mixup=args.mixup,
        scale=args.scale,
        fraction=args.fraction,
        cls=1.0,
    )


if __name__ == "__main__":
    main()
