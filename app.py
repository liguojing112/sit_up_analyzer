"""项目名称：基于深度学习的智能仰卧起坐计数与动作规范检测系统

作者信息：李国敬

GitHub：liguojing112

创建日期：2026/3/27

许可证：MIT"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import gradio as gr

from situp_analyzer.config import AnalyzerConfig
from situp_analyzer.video_processor import process_video


def _build_config(
    angle_up_threshold: float,
    angle_down_threshold: float,
    range_threshold: float,
    hand_detection_offset_ratio: float,
    shoulder_landing_ratio: float,
    consecutive_frames_for_switch: int,
    draw_annotations: bool,
) -> AnalyzerConfig:
    return AnalyzerConfig(
        angle_up_threshold=angle_up_threshold,
        angle_down_threshold=angle_down_threshold,
        range_threshold=range_threshold,
        hand_detection_offset_ratio=hand_detection_offset_ratio,
        shoulder_landing_ratio=shoulder_landing_ratio,
        consecutive_frames_for_switch=consecutive_frames_for_switch,
        draw_annotations=draw_annotations,
    )


def analyze_video(
    video_file: Optional[str],
    angle_up_threshold: float,
    angle_down_threshold: float,
    range_threshold: float,
    hand_detection_offset_ratio: float,
    shoulder_landing_ratio: float,
    consecutive_frames_for_switch: int,
    draw_annotations: bool,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, int, int, int, int, Optional[str], Optional[str]]:
    """Gradio callback: analyze uploaded video and return UI outputs."""
    if not video_file:
        raise gr.Error("请先上传视频文件。")

    config = _build_config(
        angle_up_threshold=angle_up_threshold,
        angle_down_threshold=angle_down_threshold,
        range_threshold=range_threshold,
        hand_detection_offset_ratio=hand_detection_offset_ratio,
        shoulder_landing_ratio=shoulder_landing_ratio,
        consecutive_frames_for_switch=consecutive_frames_for_switch,
        draw_annotations=draw_annotations,
    )

    progress(0, desc="准备开始分析...")
    result: Dict[str, Any] = process_video(
        video_path=video_file,
        config=config,
        output_dir="outputs",
        progress_callback=lambda p, m: progress(p, desc=m),
    )
    progress(1, desc="分析完成")

    violations = result["violations"]
    summary_text = (
        f"视频: {result['video_name']}\n"
        f"总次数: {result['total_count']}\n"
        f"手部违规: {violations['hands_off_head']}\n"
        f"幅度不足: {violations['insufficient_range']}\n"
        f"下落不充分: {violations['incomplete_landing']}"
    )

    return (
        summary_text,
        int(result["total_count"]),
        int(violations["hands_off_head"]),
        int(violations["insufficient_range"]),
        int(violations["incomplete_landing"]),
        result.get("annotated_video_path"),
        result["report_path"],
    )


def build_ui() -> gr.Blocks:
    """Build and return Gradio UI."""
    with gr.Blocks(title="智能仰卧起坐分析系统") as demo:
        gr.Markdown("# 基于深度学习的智能仰卧起坐计数与动作规范检测系统")
        gr.Markdown("上传单人侧视角仰卧起坐视频，点击开始分析。")

        with gr.Row():
            video_input = gr.Video(label="上传视频", sources=["upload"])
            preview_video = gr.Video(label="处理后标注视频（可选）")

        with gr.Accordion("参数设置（可调）", open=False):
            angle_up_threshold = gr.Slider(60, 120, value=90, step=1, label="坐起阈值角度（小于此值判定进入 up）")
            angle_down_threshold = gr.Slider(130, 180, value=160, step=1, label="躺下阈值角度（大于此值判定进入 down）")
            range_threshold = gr.Slider(50, 120, value=80, step=1, label="幅度不足阈值（周期最小角度大于该值判违规）")
            hand_detection_offset_ratio = gr.Slider(0.05, 0.5, value=0.2, step=0.01, label="手部离头检测比例")
            shoulder_landing_ratio = gr.Slider(0.8, 1.0, value=0.95, step=0.01, label="下落到位判定比例")
            consecutive_frames_for_switch = gr.Slider(1, 8, value=3, step=1, label="状态切换连续帧要求")
            draw_annotations = gr.Checkbox(value=True, label="生成标注视频")

        analyze_btn = gr.Button("开始分析", variant="primary")

        summary_text = gr.Textbox(label="分析结果", lines=8)
        with gr.Row():
            total_count_num = gr.Number(label="总完成个数", precision=0)
            hands_off_num = gr.Number(label="手部违规次数", precision=0)
            insufficient_num = gr.Number(label="幅度不足次数", precision=0)
            incomplete_num = gr.Number(label="下落不充分次数", precision=0)

        report_file = gr.File(label="下载 JSON 报告")

        analyze_btn.click(
            fn=analyze_video,
            inputs=[
                video_input,
                angle_up_threshold,
                angle_down_threshold,
                range_threshold,
                hand_detection_offset_ratio,
                shoulder_landing_ratio,
                consecutive_frames_for_switch,
                draw_annotations,
            ],
            outputs=[
                summary_text,
                total_count_num,
                hands_off_num,
                insufficient_num,
                incomplete_num,
                preview_video,
                report_file,
            ],
        )

    return demo


if __name__ == "__main__":
    Path("outputs").mkdir(parents=True, exist_ok=True)
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860)
