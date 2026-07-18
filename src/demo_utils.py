"""Utilities for running PatchCore on images and videos."""

from __future__ import annotations

import csv
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import pandas as pd
import torch
from anomalib.engine import Engine
from anomalib.models import Patchcore

try:
    from .yolo_utils import (
        YOLO_WEIGHTS_PATH,
        YoloDefectSegmenter,
        YoloPrediction,
        draw_chinese_texts,
    )
except ImportError:
    from yolo_utils import (
        YOLO_WEIGHTS_PATH,
        YoloDefectSegmenter,
        YoloPrediction,
        draw_chinese_texts,
    )

CHECKPOINT_PATH = Path(
    "outputs/patchcore_screw/Patchcore/MVTecAD/screw/v0/weights/lightning/model.ckpt"
)
OUTPUT_ROOT = Path("outputs/web_demo")
MODEL_IMAGE_SIZE = 256
HEATMAP_MAX_VALUE = 0.6


@dataclass
class ImagePrediction:
    """Artifacts produced for a single image."""

    score: float
    label: str
    heatmap_path: Path
    overlay_path: Path
    mask_path: Path
    summary: str
    defect_type: str
    yolo_confidence: float | None


@dataclass
class VideoPrediction:
    """Artifacts produced for a video."""

    output_video_path: Path
    csv_path: Path
    summary: str
    frame_table: pd.DataFrame


class PatchCoreDemo:
    """Small wrapper around Anomalib inference for local demos."""

    def __init__(
        self,
        checkpoint_path: str | Path = CHECKPOINT_PATH,
        output_root: str | Path = OUTPUT_ROOT,
        accelerator: str = "gpu",
        yolo_enabled: bool = False,
        yolo_weights_path: str | Path = YOLO_WEIGHTS_PATH,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.output_root = Path(output_root)
        self.accelerator = accelerator
        self.yolo_enabled = yolo_enabled
        self.yolo_weights_path = Path(yolo_weights_path)
        self.output_root.mkdir(parents=True, exist_ok=True)

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                "未找到 PatchCore 权重："
                f"{self.checkpoint_path.resolve()}。"
                "请先运行 src/train.py 完成训练。"
            )

        if accelerator == "gpu" and not torch.cuda.is_available():
            self.accelerator = "cpu"

        torch.set_float32_matmul_precision("high")
        self._engine = Engine(
            accelerator=self.accelerator,
            devices=1,
            default_root_dir=self.output_root / "runtime",
        )
        self._model = Patchcore()
        self._weights_loaded = False
        self._inference_lock = Lock()
        self._yolo: YoloDefectSegmenter | None = None

    def predict_image(
        self,
        image_path: str | Path,
        threshold: float,
        yolo_confidence: float = 0.25,
    ) -> ImagePrediction:
        """Run PatchCore on one image and export visualizations."""
        self._validate_thresholds(threshold, yolo_confidence)
        image_path = Path(image_path)
        prediction = self._predict_path(image_path)[0]

        score = float(prediction.pred_score)
        label = "NG" if score >= threshold else "OK"

        original = self._read_bgr(image_path)
        heatmap = self._anomaly_map_to_heatmap(prediction.anomaly_map, original.shape[:2])
        overlay = cv2.addWeighted(original, 0.62, heatmap, 0.38, 0.0)
        mask = self._prediction_mask_to_image(prediction.pred_mask, original.shape[:2])

        defect_type = "正常"
        defect_confidence: float | None = None
        if label == "NG":
            defect_type = "未知缺陷"
            if self.yolo_enabled:
                yolo_prediction = self._get_yolo().predict(
                    original,
                    confidence=yolo_confidence,
                )
                overlay = YoloDefectSegmenter.render(overlay, yolo_prediction)
                if yolo_prediction.primary is not None:
                    defect_type = yolo_prediction.primary.display_name
                    defect_confidence = yolo_prediction.primary.confidence
        overlay = self._draw_status(
            overlay,
            score=score,
            label=label,
            defect_type=defect_type,
        )

        stem = self._artifact_stem(image_path.stem)
        image_output_dir = self.output_root / "images"
        image_output_dir.mkdir(parents=True, exist_ok=True)

        heatmap_path = image_output_dir / f"{stem}_heatmap.png"
        overlay_path = image_output_dir / f"{stem}_overlay.png"
        mask_path = image_output_dir / f"{stem}_mask.png"

        cv2.imwrite(str(heatmap_path), heatmap)
        cv2.imwrite(str(overlay_path), overlay)
        cv2.imwrite(str(mask_path), mask)

        confidence_text = (
            f"{defect_confidence:.4f}"
            if defect_confidence is not None
            else "无匹配"
        )
        summary = (
            f"检测结果：{label}\n"
            f"缺陷类型：{defect_type}\n"
            f"异常分数：{score:.4f}\n"
            f"判定阈值：{threshold:.4f}\n"
            f"YOLO 置信度：{confidence_text}\n"
            f"运行设备：{self.accelerator.upper()}"
        )
        return ImagePrediction(
            score=score,
            label=label,
            heatmap_path=heatmap_path,
            overlay_path=overlay_path,
            mask_path=mask_path,
            summary=summary,
            defect_type=defect_type,
            yolo_confidence=defect_confidence,
        )

    def predict_video(
        self,
        video_path: str | Path,
        threshold: float,
        frame_stride: int,
        min_consecutive_ng: int,
        yolo_confidence: float = 0.25,
    ) -> VideoPrediction:
        """Run PatchCore on sampled video frames and export a rendered video."""
        self._validate_thresholds(threshold, yolo_confidence)
        video_path = Path(video_path)
        if frame_stride < 1:
            raise ValueError("抽帧间隔 frame_stride 必须至少为 1。")
        if min_consecutive_ng < 1:
            raise ValueError("连续异常帧数 min_consecutive_ng 必须至少为 1。")

        frame_stride = int(frame_stride)
        min_consecutive_ng = int(min_consecutive_ng)

        artifact_dir = self.output_root / "videos" / self._artifact_stem(video_path.stem)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="patchcore_frames_") as temp_dir:
            extracted_frames_dir = Path(temp_dir)
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise ValueError(f"Unable to open video: {video_path}")

            fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

            analyzed_indices: list[int] = []
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % frame_stride == 0:
                    frame_path = extracted_frames_dir / f"frame_{frame_index:06d}.png"
                    cv2.imwrite(str(frame_path), frame)
                    analyzed_indices.append(frame_index)
                frame_index += 1
            capture.release()

            if not analyzed_indices:
                raise ValueError("No frames were extracted from the input video")

            predictions = self._predict_path(extracted_frames_dir)
            prediction_by_frame = {
                self._frame_index_from_prediction(prediction): prediction
                for prediction in predictions
            }

        csv_path = artifact_dir / "frame_scores.csv"
        output_video_path = artifact_dir / "annotated.mp4"
        writer = cv2.VideoWriter(
            str(output_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise ValueError(f"Unable to create output video: {output_video_path}")

        capture = cv2.VideoCapture(str(video_path))
        frame_rows: list[dict[str, float | int | str]] = []
        consecutive_ng = 0
        max_consecutive_ng = 0
        max_score = 0.0
        selected_ng_frames = 0
        frame_index = 0
        current_heatmap: np.ndarray | None = None
        current_score = 0.0
        current_label = "OK"
        current_defect_type = "正常"
        current_yolo_confidence: float | None = None
        current_yolo_prediction: YoloPrediction | None = None
        defect_counts: Counter[str] = Counter()

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index in prediction_by_frame:
                prediction = prediction_by_frame[frame_index]
                current_score = float(prediction.pred_score)
                current_label = "NG" if current_score >= threshold else "OK"
                current_heatmap = self._anomaly_map_to_heatmap(
                    prediction.anomaly_map,
                    frame.shape[:2],
                )
                current_defect_type = "正常" if current_label == "OK" else "未知缺陷"
                current_yolo_confidence = None
                current_yolo_prediction = None
                if current_label == "NG" and self.yolo_enabled:
                    current_yolo_prediction = self._get_yolo().predict(
                        frame,
                        confidence=yolo_confidence,
                    )
                    if current_yolo_prediction.primary is not None:
                        current_defect_type = (
                            current_yolo_prediction.primary.display_name
                        )
                        current_yolo_confidence = (
                            current_yolo_prediction.primary.confidence
                        )
                if current_label == "NG":
                    defect_counts[current_defect_type] += 1

                consecutive_ng = consecutive_ng + 1 if current_label == "NG" else 0
                max_consecutive_ng = max(max_consecutive_ng, consecutive_ng)
                selected_ng_frames += int(current_label == "NG")
                max_score = max(max_score, current_score)

                frame_rows.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_sec": round(frame_index / fps, 3),
                        "score": round(current_score, 6),
                        "result": current_label,
                        "defect_type": current_defect_type,
                        "yolo_confidence": (
                            round(current_yolo_confidence, 6)
                            if current_yolo_confidence is not None
                            else None
                        ),
                    }
                )

            if current_heatmap is not None:
                rendered = cv2.addWeighted(frame, 0.62, current_heatmap, 0.38, 0.0)
                if self.yolo_enabled:
                    rendered = YoloDefectSegmenter.render(
                        rendered,
                        current_yolo_prediction,
                    )
                rendered = self._draw_status(
                    rendered,
                    score=current_score,
                    label=current_label,
                    defect_type=current_defect_type,
                )
                if frame_index % frame_stride != 0:
                    cv2.putText(
                        rendered,
                        "held result",
                        (20, 104),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (220, 220, 220),
                        1,
                        cv2.LINE_AA,
                    )
            else:
                rendered = frame
                cv2.putText(
                    rendered,
                    "Waiting for sample",
                    (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            writer.write(rendered)
            frame_index += 1

        capture.release()
        writer.release()

        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            fieldnames = [
                "frame_index",
                "timestamp_sec",
                "score",
                "result",
                "defect_type",
                "yolo_confidence",
            ]
            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            csv_writer.writeheader()
            csv_writer.writerows(frame_rows)

        video_label = "NG" if max_consecutive_ng >= min_consecutive_ng else "OK"
        video_defect_type = (
            defect_counts.most_common(1)[0][0]
            if video_label == "NG" and defect_counts
            else "正常"
        )
        summary = (
            f"视频判定：{video_label}\n"
            f"主要缺陷类型：{video_defect_type}\n"
            f"已分析帧：{len(frame_rows)} / {frame_index}\n"
            f"抽帧间隔：每 {frame_stride} 帧分析一次\n"
            f"异常阈值：{threshold:.4f}\n"
            f"连续异常规则：{min_consecutive_ng} 个采样帧\n"
            f"最高异常分数：{max_score:.4f}\n"
            f"异常采样帧数：{selected_ng_frames}\n"
            f"最大连续异常采样帧：{max_consecutive_ng}"
        )
        return VideoPrediction(
            output_video_path=output_video_path,
            csv_path=csv_path,
            summary=summary,
            frame_table=pd.DataFrame(frame_rows),
        )

    def _get_yolo(self) -> YoloDefectSegmenter:
        """Build the YOLO model only when an NG sample needs classification."""
        if self._yolo is None:
            self._yolo = YoloDefectSegmenter(
                weights_path=self.yolo_weights_path,
                accelerator=self.accelerator,
            )
        return self._yolo

    @staticmethod
    def _validate_thresholds(threshold: float, yolo_confidence: float) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("异常判定阈值必须落在 [0, 1] 区间。")
        if not 0.0 <= yolo_confidence <= 1.0:
            raise ValueError("YOLO 置信度阈值必须落在 [0, 1] 区间。")

    def _predict_path(self, data_path: Path):
        """Run Anomalib prediction for one file or a directory of files."""
        with self._inference_lock:
            predictions = self._engine.predict(
                model=self._model,
                ckpt_path=self.checkpoint_path if not self._weights_loaded else None,
                data_path=data_path,
                return_predictions=True,
            )
            self._weights_loaded = True
            return predictions

    @staticmethod
    def _artifact_stem(stem: str) -> str:
        return f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

    @staticmethod
    def _read_bgr(image_path: Path) -> np.ndarray:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to read image: {image_path}")
        return image

    @staticmethod
    def _frame_index_from_prediction(prediction) -> int:
        image_path = Path(prediction.image_path[0])
        return int(image_path.stem.split("_")[-1])

    @staticmethod
    def _tensor_to_numpy(tensor) -> np.ndarray:
        if tensor is None:
            raise ValueError("Prediction tensor is missing")
        array = tensor.detach().float().cpu().numpy()
        return np.squeeze(array)

    def _anomaly_map_to_heatmap(self, anomaly_map, shape: tuple[int, int]) -> np.ndarray:
        map_array = self._tensor_to_numpy(anomaly_map)
        map_array = cv2.resize(map_array, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        normalized = (
            np.clip(map_array / HEATMAP_MAX_VALUE, 0.0, 1.0) * 255.0
        ).astype(np.uint8)
        return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

    def _prediction_mask_to_image(self, pred_mask, shape: tuple[int, int]) -> np.ndarray:
        mask_array = self._tensor_to_numpy(pred_mask)
        mask_array = cv2.resize(mask_array, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        mask_array = (mask_array > 0).astype(np.uint8) * 255
        return cv2.cvtColor(mask_array, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _draw_status(
        frame: np.ndarray,
        score: float,
        label: str,
        defect_type: str | None = None,
    ) -> np.ndarray:
        color = (0, 0, 255) if label == "NG" else (0, 200, 0)
        cv2.putText(
            frame,
            f"{label}  score={score:.4f}",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            color,
            2,
            cv2.LINE_AA,
        )
        if label == "NG" and defect_type and defect_type != "正常":
            frame = draw_chinese_texts(
                frame,
                [(f"缺陷：{defect_type}", (20, 70), color)],
                font_size=20,
            )
        return frame
