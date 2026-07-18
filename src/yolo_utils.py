"""YOLO segmentation inference and rendering for known screw defects."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch

YOLO_WEIGHTS_PATH = Path("outputs/yolo_screw/train/weights/best.pt")

DEFECT_NAMES_ZH = {
    "manipulated_front": "头部变形",
    "scratch_head": "头部划痕",
    "scratch_neck": "颈部划痕",
    "thread_side": "侧面螺纹缺陷",
    "thread_top": "顶部螺纹缺陷",
}

MASK_COLORS = (
    (0, 80, 255),
    (255, 80, 0),
    (0, 200, 255),
    (200, 0, 200),
    (0, 200, 80),
)

_FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/System/Library/Fonts/PingFang.ttc"),
    Path("/System/Library/Fonts/STHeiti Light.ttc"),
)


@dataclass
class DefectDetection:
    """One segmented known defect."""

    class_id: int
    class_name: str
    display_name: str
    confidence: float
    mask: np.ndarray


@dataclass
class YoloPrediction:
    """Known-defect detections returned for one image."""

    detections: list[DefectDetection]

    @property
    def primary(self) -> DefectDetection | None:
        return max(self.detections, key=lambda item: item.confidence, default=None)


@lru_cache(maxsize=1)
def _resolve_chinese_font_path() -> Path | None:
    for candidate in _FONT_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def draw_chinese_texts(
    frame_bgr: np.ndarray,
    labels: list[tuple[str, tuple[int, int], tuple[int, int, int]]],
    font_size: int = 18,
) -> np.ndarray:
    """
    Draw Chinese-capable labels onto a BGR image.

    Falls back to OpenCV ASCII text when no CJK font is available, so the
    demo still works on minimal Linux containers without Chinese fonts.
    """
    if not labels:
        return frame_bgr

    font_path = _resolve_chinese_font_path()
    if font_path is None:
        rendered = frame_bgr
        for text, (x, y), color in labels:
            cv2.putText(
                rendered,
                text,
                (x, max(22, y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        return rendered

    from PIL import Image, ImageDraw, ImageFont

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except OSError:
        font = ImageFont.load_default()

    for text, (x, y), color_bgr in labels:
        color_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
        text_y = max(4, y - font_size - 4)
        bbox = draw.textbbox((x, text_y), text, font=font)
        pad = 2
        draw.rectangle(
            (
                bbox[0] - pad,
                bbox[1] - pad,
                bbox[2] + pad,
                bbox[3] + pad,
            ),
            fill=(0, 0, 0),
        )
        draw.text((x, text_y), text, font=font, fill=color_rgb)

    return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


class YoloDefectSegmenter:
    """Lazy, serialized wrapper around an Ultralytics segmentation model."""

    def __init__(self, weights_path: str | Path, accelerator: str = "gpu") -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                "未找到 YOLO 权重："
                f"{self.weights_path.resolve()}。"
                "请先运行 src/train_yolo.py，或在网页高级设置中关闭 YOLO。"
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "未安装 Ultralytics。请先运行 scripts/setup.ps1 安装依赖。"
            ) from exc

        self.device = "0" if accelerator == "gpu" and torch.cuda.is_available() else "cpu"
        self._model = YOLO(str(self.weights_path))
        self._lock = Lock()

    def predict(self, image: np.ndarray, confidence: float) -> YoloPrediction:
        """Segment known defects in one BGR image."""
        if image is None or image.size == 0:
            raise ValueError("YOLO 推理输入图像为空。")
        if not 0 <= confidence <= 1:
            raise ValueError("YOLO 置信度必须落在 [0, 1] 区间。")

        height, width = image.shape[:2]
        with self._lock:
            result = self._model.predict(
                source=image,
                conf=confidence,
                device=self.device,
                verbose=False,
            )[0]

        detections: list[DefectDetection] = []
        if result.boxes is None or result.masks is None or len(result.boxes) == 0:
            return YoloPrediction(detections=detections)

        masks = result.masks.data.detach().float().cpu().numpy()
        class_ids = result.boxes.cls.detach().int().cpu().tolist()
        confidences = result.boxes.conf.detach().float().cpu().tolist()
        names = result.names

        for mask, class_id, score in zip(masks, class_ids, confidences):
            resized_mask = cv2.resize(
                mask,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            binary_mask = resized_mask >= 0.5
            if not np.any(binary_mask):
                continue
            class_name = str(names[int(class_id)])
            detections.append(
                DefectDetection(
                    class_id=int(class_id),
                    class_name=class_name,
                    display_name=DEFECT_NAMES_ZH.get(class_name, class_name),
                    confidence=float(score),
                    mask=binary_mask,
                )
            )
        return YoloPrediction(detections=detections)

    @staticmethod
    def render(
        frame: np.ndarray,
        prediction: YoloPrediction | None,
        alpha: float = 0.35,
    ) -> np.ndarray:
        """Draw segmentation masks, contours, and Chinese labels on a BGR frame."""
        rendered = frame.copy()
        if prediction is None or not prediction.detections:
            return rendered

        color_layer = rendered.copy()
        text_labels: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []

        for detection in prediction.detections:
            color = MASK_COLORS[detection.class_id % len(MASK_COLORS)]
            color_layer[detection.mask] = color

        rendered = cv2.addWeighted(rendered, 1.0 - alpha, color_layer, alpha, 0.0)

        for detection in prediction.detections:
            color = MASK_COLORS[detection.class_id % len(MASK_COLORS)]
            mask_image = detection.mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(
                mask_image,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            if not contours:
                continue
            cv2.drawContours(rendered, contours, -1, color, 2)
            x, y, _, _ = cv2.boundingRect(max(contours, key=cv2.contourArea))
            label = f"{detection.display_name} {detection.confidence:.2f}"
            text_labels.append((label, (x, y), color))

        return draw_chinese_texts(rendered, text_labels, font_size=18)
