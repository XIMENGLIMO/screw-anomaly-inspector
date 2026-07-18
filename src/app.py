"""Gradio app for PatchCore image and video demos."""

from __future__ import annotations

import argparse
import os
import socket
from pathlib import Path

import gradio as gr

try:
    from .demo_utils import CHECKPOINT_PATH, PatchCoreDemo
    from .yolo_utils import YOLO_WEIGHTS_PATH
except ImportError:
    from demo_utils import CHECKPOINT_PATH, PatchCoreDemo
    from yolo_utils import YOLO_WEIGHTS_PATH

_PREDICTORS: dict[tuple[str, str, bool, str], PatchCoreDemo] = {}

APP_CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto; }
.result-box textarea { font-size: 16px !important; font-weight: 600; }
.hint { color: #64748b; font-size: 14px; }
"""


def find_available_port(host: str, preferred: int, attempts: int = 20) -> int:
    """
    Return the first free TCP port starting from `preferred`.

    Gradio previously failed hard when 7860 was occupied. Scanning a small
    contiguous range keeps the documented default when possible while still
    recovering from local conflicts.
    """
    if preferred < 1 or preferred > 65535:
        raise ValueError(f"非法端口：{preferred}")
    if attempts < 1:
        raise ValueError("attempts 必须至少为 1")

    last_error: OSError | None = None
    for offset in range(attempts):
        port = preferred + offset
        if port > 65535:
            break
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError as exc:
                last_error = exc
                continue
            return port

    raise OSError(
        f"在 {preferred}-{min(preferred + attempts - 1, 65535)} 范围内找不到可用端口。"
        f"最后一个错误：{last_error}"
    )


def get_predictor(
    checkpoint_path: str,
    accelerator: str,
    yolo_enabled: bool,
    yolo_weights_path: str,
) -> PatchCoreDemo:
    """Reuse predictors between requests to avoid rebuilding settings each time."""
    resolved_checkpoint = str(Path(checkpoint_path).resolve())
    resolved_yolo_weights = str(Path(yolo_weights_path).resolve())
    enabled = bool(yolo_enabled)
    key = (resolved_checkpoint, accelerator, enabled, resolved_yolo_weights)

    if enabled and not Path(resolved_yolo_weights).is_file():
        raise FileNotFoundError(
            "已启用 YOLO，但未找到权重文件："
            f"{resolved_yolo_weights}。"
            "请先运行 src/train_yolo.py，或取消勾选“启用 YOLO 已知缺陷分割”。"
        )

    if key not in _PREDICTORS:
        _PREDICTORS[key] = PatchCoreDemo(
            checkpoint_path=resolved_checkpoint,
            accelerator=accelerator,
            yolo_enabled=enabled,
            yolo_weights_path=resolved_yolo_weights,
        )
    return _PREDICTORS[key]


def _raise_ui_error(exc: Exception) -> None:
    """Convert backend exceptions into Gradio-visible errors."""
    if isinstance(exc, gr.Error):
        raise exc
    raise gr.Error(str(exc)) from exc


def run_image_demo(
    image_path: str | None,
    threshold: float,
    accelerator: str,
    checkpoint_path: str,
    yolo_enabled: bool,
    yolo_weights_path: str,
    yolo_confidence: float,
):
    """Run image inference and format outputs for the UI."""
    if not image_path:
        raise gr.Error("请先上传一张图片。")

    try:
        predictor = get_predictor(
            checkpoint_path,
            accelerator,
            yolo_enabled,
            yolo_weights_path,
        )
        result = predictor.predict_image(
            image_path=image_path,
            threshold=threshold,
            yolo_confidence=yolo_confidence,
        )
    except Exception as exc:  # noqa: BLE001 - surface all inference failures in UI
        _raise_ui_error(exc)

    return (
        str(result.heatmap_path),
        str(result.overlay_path),
        str(result.mask_path),
        result.summary,
    )


def run_video_demo(
    video_path: str | None,
    threshold: float,
    frame_stride: int,
    min_consecutive_ng: int,
    accelerator: str,
    checkpoint_path: str,
    yolo_enabled: bool,
    yolo_weights_path: str,
    yolo_confidence: float,
):
    """Run video inference and format outputs for the UI."""
    if not video_path:
        raise gr.Error("请先上传一个视频。")

    try:
        predictor = get_predictor(
            checkpoint_path,
            accelerator,
            yolo_enabled,
            yolo_weights_path,
        )
        result = predictor.predict_video(
            video_path=video_path,
            threshold=threshold,
            frame_stride=int(frame_stride),
            min_consecutive_ng=int(min_consecutive_ng),
            yolo_confidence=yolo_confidence,
        )
    except Exception as exc:  # noqa: BLE001 - surface all inference failures in UI
        _raise_ui_error(exc)

    return (
        str(result.output_video_path),
        result.frame_table.rename(
            columns={
                "frame_index": "帧序号",
                "timestamp_sec": "时间（秒）",
                "score": "异常分数",
                "result": "判定",
                "defect_type": "缺陷类型",
                "yolo_confidence": "YOLO 置信度",
            }
        ),
        str(result.csv_path),
        result.summary,
    )


def build_app() -> gr.Blocks:
    """Create the Gradio app."""
    default_checkpoint = str(CHECKPOINT_PATH.resolve())
    default_yolo_weights = str(YOLO_WEIGHTS_PATH.resolve())
    default_accelerator = "gpu"
    yolo_ready = YOLO_WEIGHTS_PATH.is_file()

    with gr.Blocks(title="PatchCore + YOLO 螺丝缺陷检测") as demo:
        gr.Markdown(
            """
            # PatchCore + YOLO 螺丝缺陷检测
            **PatchCore** 负责判断是否异常（OK/NG），**YOLO 分割**负责定位并识别已知缺陷类型。

            > 基于 MVTec AD `screw` 数据的演示系统。同类场景可直接验证；
            > 换镜头、换光照、换产品时需要重新校准阈值并补充标注数据。
            >
            > YOLO 仅在 PatchCore 判定为 **NG** 且已启用时运行；
            > 未命中已知类别时显示“未知缺陷”。
            """
        )

        with gr.Accordion("高级设置", open=False):
            checkpoint_path = gr.Textbox(
                label="PatchCore 权重路径",
                value=default_checkpoint,
            )
            yolo_enabled = gr.Checkbox(
                label="启用 YOLO 已知缺陷分割",
                value=yolo_ready,
                info=(
                    "已检测到 YOLO 权重"
                    if yolo_ready
                    else "未检测到 YOLO 权重，请先训练或手动填写正确路径后再启用"
                ),
            )
            yolo_weights_path = gr.Textbox(
                label="YOLO 分割权重路径",
                value=default_yolo_weights,
            )
            yolo_confidence = gr.Slider(
                label="YOLO 置信度阈值",
                minimum=0.05,
                maximum=0.95,
                value=0.25,
                step=0.05,
            )
            accelerator = gr.Dropdown(
                label="运行设备",
                choices=["gpu", "cpu"],
                value=default_accelerator,
            )

        with gr.Tabs():
            with gr.Tab("图片检测"):
                with gr.Row():
                    image_input = gr.Image(label="上传待检测图片", type="filepath")
                    with gr.Column():
                        threshold_image = gr.Slider(
                            label="异常判定阈值",
                            minimum=0.0,
                            maximum=1.0,
                            value=0.5,
                            step=0.01,
                        )
                        gr.Markdown(
                            "分数大于或等于阈值时判为 NG。建议从 0.50 开始校准。",
                            elem_classes="hint",
                        )
                        image_button = gr.Button("开始图片检测", variant="primary")
                        image_summary = gr.Textbox(
                            label="检测结果",
                            lines=6,
                            elem_classes="result-box",
                        )
                with gr.Row():
                    heatmap_output = gr.Image(label="异常热力图（PatchCore）")
                    overlay_output = gr.Image(label="热力图 + YOLO 分割叠加")
                    mask_output = gr.Image(label="预测缺陷掩膜（PatchCore）")

                image_button.click(
                    fn=run_image_demo,
                    inputs=[
                        image_input,
                        threshold_image,
                        accelerator,
                        checkpoint_path,
                        yolo_enabled,
                        yolo_weights_path,
                        yolo_confidence,
                    ],
                    outputs=[
                        heatmap_output,
                        overlay_output,
                        mask_output,
                        image_summary,
                    ],
                )

            with gr.Tab("视频检测"):
                with gr.Row():
                    video_input = gr.Video(label="上传待检测视频")
                    with gr.Column():
                        threshold_video = gr.Slider(
                            label="异常判定阈值",
                            minimum=0.0,
                            maximum=1.0,
                            value=0.5,
                            step=0.01,
                        )
                        frame_stride = gr.Slider(
                            label="每隔多少帧分析一次",
                            minimum=1,
                            maximum=10,
                            value=1,
                            step=1,
                        )
                        min_consecutive_ng = gr.Slider(
                            label="连续多少个采样帧异常才判整段 NG",
                            minimum=1,
                            maximum=20,
                            value=3,
                            step=1,
                        )
                        gr.Markdown(
                            "长视频可将抽帧间隔调为 2～3，以缩短处理时间。"
                            "中间未采样帧会沿用最近一次采样结果（held result）。",
                            elem_classes="hint",
                        )
                        video_button = gr.Button("开始视频检测", variant="primary")
                        video_summary = gr.Textbox(
                            label="视频检测结果",
                            lines=9,
                            elem_classes="result-box",
                        )
                video_output = gr.Video(label="带热力图和缺陷分割的检测视频")
                frame_table_output = gr.Dataframe(
                    label="采样帧检测结果",
                    wrap=True,
                )
                csv_output = gr.File(label="下载逐帧分数 CSV")

                video_button.click(
                    fn=run_video_demo,
                    inputs=[
                        video_input,
                        threshold_video,
                        frame_stride,
                        min_consecutive_ng,
                        accelerator,
                        checkpoint_path,
                        yolo_enabled,
                        yolo_weights_path,
                        yolo_confidence,
                    ],
                    outputs=[
                        video_output,
                        frame_table_output,
                        csv_output,
                        video_summary,
                    ],
                )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动 PatchCore + YOLO 本地网页 Demo")
    parser.add_argument(
        "--host",
        default=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        help="监听地址，默认 127.0.0.1",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        help="首选端口；被占用时会自动向后尝试",
    )
    parser.add_argument(
        "--port-attempts",
        type=int,
        default=20,
        help="端口被占用时最多向后尝试多少个连续端口",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="开启 Gradio 临时公网分享（默认关闭）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    selected_port = find_available_port(args.host, args.port, args.port_attempts)
    if selected_port != args.port:
        print(
            f"端口 {args.port} 已被占用，自动切换到 {selected_port}。"
            f"请访问 http://{args.host}:{selected_port}"
        )

    app = build_app()
    app.queue(max_size=4, default_concurrency_limit=1)
    app.launch(
        server_name=args.host,
        server_port=selected_port,
        share=args.share,
        show_error=True,
        css=APP_CSS,
    )
