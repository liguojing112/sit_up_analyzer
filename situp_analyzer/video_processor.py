"""项目名称：基于深度学习的智能仰卧起坐计数与动作规范检测系统

作者信息：李国敬

GitHub：liguojing112

创建日期：2026/3/27

许可证：MIT"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional

import cv2
import imageio_ffmpeg

from .analysis import SitUpStateMachine
from .config import AnalyzerConfig
from .io_utils import ensure_output_dir, save_json_report
from .pose_estimator import PoseEstimator
from .visualization import draw_overlay


def _convert_to_browser_playable_mp4(source_video_path: Path) -> Optional[Path]:
    """将视频转码为浏览器兼容的 H.264 MP4。

    返回转码后路径；若转码失败则返回 None。
    """
    if not source_video_path.exists():
        return None

    ffmpeg_executable = imageio_ffmpeg.get_ffmpeg_exe()
    converted_path = source_video_path.with_name(f"{source_video_path.stem}_web.mp4")
    command = [
        ffmpeg_executable,
        "-y",
        "-i",
        str(source_video_path),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(converted_path),
    ]
    # OpenCV 不提供稳定的跨平台命令执行 API，这里用标准库 subprocess。
    import subprocess

    completed_process = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed_process.returncode != 0:
        return None
    if not converted_path.exists() or converted_path.stat().st_size == 0:
        return None
    return converted_path


def process_video(
    video_path: str,
    config: AnalyzerConfig,
    output_dir: str = "outputs",
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """执行整段视频分析流程。

    Parameters
    ----------
    video_path:
        输入视频路径（本地文件）。
    config:
        分析参数，包括阈值、防抖帧数、是否生成标注视频等。
    output_dir:
        结果输出目录，包含 JSON 报告和可选的标注视频。
    progress_callback:
        可选进度回调函数，签名为 ``(progress_ratio, message)``，
        用于驱动 Gradio 前端进度展示。

    Returns
    -------
    Dict[str, Any]
        包含计数、违规统计、参数快照、元信息及输出文件路径。
    """
    source = Path(video_path)
    if not source.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_path = Path(output_dir)
    ensure_output_dir(output_path)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError("Unable to open input video.")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_stem = source.stem
    annotated_video_path = output_path / f"{video_stem}_annotated.mp4"
    report_path = output_path / f"{video_stem}_report.json"

    writer: Optional[cv2.VideoWriter] = None
    writer_ready = False
    writer_codec = ""
    if config.draw_annotations:
        # Windows 下不同机器可用编码器差异很大，这里按顺序尝试并回退。
        writer_plan = [
            ("mp4v", output_path / f"{video_stem}_annotated.mp4"),
            ("MJPG", output_path / f"{video_stem}_annotated.avi"),
        ]
        for codec_name, candidate_path in writer_plan:
            fourcc = cv2.VideoWriter_fourcc(*codec_name)
            candidate_writer = cv2.VideoWriter(str(candidate_path), fourcc, fps, (width, height))
            if candidate_writer.isOpened():
                writer = candidate_writer
                writer_ready = True
                writer_codec = codec_name
                annotated_video_path = candidate_path
                break
            candidate_writer.release()

    pose_estimator = PoseEstimator(min_visibility=config.min_landmark_visibility)
    analyzer = SitUpStateMachine(config=config)

    processed_frames = 0
    valid_pose_frames = 0
    skipped_frames = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            # 1) 姿态估计；2) 状态机更新；3) 可选可视化写盘。
            pose_data = pose_estimator.estimate(frame)
            frame_result = analyzer.process_frame(pose_data)
            if pose_data.visibility_ok:
                valid_pose_frames += 1
            else:
                # 关键点不完整的帧计入 skipped，便于后续评估视频质量。
                skipped_frames += 1

            if writer is not None and writer_ready:
                overlay_frame = draw_overlay(frame, pose_data, frame_result)
                writer.write(overlay_frame)

            processed_frames += 1
            if progress_callback and frame_count > 0:
                progress_callback(processed_frames / frame_count, f"处理中: {processed_frames}/{frame_count} 帧")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        pose_estimator.close()

    violations = analyzer.get_violations()
    # 汇总输出主结果，parameters 字段用于追踪本次实验配置。
    result_data: Dict[str, Any] = {
        "video_name": source.name,
        "total_count": analyzer.count,
        "violations": violations,
        "parameters": {
            "angle_up_threshold": config.angle_up_threshold,
            "angle_down_threshold": config.angle_down_threshold,
            "range_threshold": config.range_threshold,
            "hand_detection_offset_ratio": config.hand_detection_offset_ratio,
            "shoulder_landing_ratio": config.shoulder_landing_ratio,
            "consecutive_frames_for_switch": config.consecutive_frames_for_switch,
            "draw_annotations": config.draw_annotations,
        },
        "meta": {
            "fps": fps,
            "frame_count": processed_frames,
            "valid_pose_frames": valid_pose_frames,
            "skipped_frames": skipped_frames,
            "annotated_writer_ready": writer_ready,
            "annotated_writer_codec": writer_codec,
        },
    }

    save_json_report(result_data, report_path)

    # 返回绝对路径，便于界面层直接做文件展示与下载。
    result_data["report_path"] = str(report_path.resolve())
    if config.draw_annotations and writer_ready and annotated_video_path.exists():
        playable_path = _convert_to_browser_playable_mp4(annotated_video_path)
        final_video_path = playable_path if playable_path is not None else annotated_video_path
        result_data["annotated_video_path"] = str(final_video_path.resolve())
    else:
        result_data["annotated_video_path"] = None
    return result_data
