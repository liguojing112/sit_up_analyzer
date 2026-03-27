"""项目名称：基于深度学习的智能仰卧起坐计数与动作规范检测系统

作者信息：李国敬

GitHub：liguojing112

创建日期：2026/3/27

许可证：MIT"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .analysis import FrameAnalysisResult
from .pose_estimator import PoseFrameData


def _draw_point(frame: np.ndarray, point: Optional[tuple[float, float]], color: tuple[int, int, int]) -> None:
    """在给定帧上绘制单个关键点。"""
    if point is None:
        return
    cv2.circle(frame, (int(point[0]), int(point[1])), 5, color, -1)


def draw_overlay(
    frame: np.ndarray,
    pose_data: PoseFrameData,
    frame_result: FrameAnalysisResult,
) -> np.ndarray:
    """绘制可解释性叠加层。

    叠加内容包括：
    - 关键点（肩、髋、膝、双腕）
    - 骨架线（肩-髋、髋-膝）
    - 文本信息（角度、状态、计数、周期手部违规标记）
    """
    output = frame.copy()

    # 不同关键点使用不同颜色，便于演示时快速区分。
    _draw_point(output, pose_data.shoulder_center, (0, 255, 0))
    _draw_point(output, pose_data.hip_center, (255, 0, 0))
    _draw_point(output, pose_data.knee_center, (0, 0, 255))
    _draw_point(output, pose_data.wrist_left, (255, 255, 0))
    _draw_point(output, pose_data.wrist_right, (255, 255, 0))

    if pose_data.shoulder_center and pose_data.hip_center:
        # 躯干主线：肩 -> 髋
        cv2.line(
            output,
            (int(pose_data.shoulder_center[0]), int(pose_data.shoulder_center[1])),
            (int(pose_data.hip_center[0]), int(pose_data.hip_center[1])),
            (200, 200, 200),
            2,
        )
    if pose_data.hip_center and pose_data.knee_center:
        # 大腿参考线：髋 -> 膝
        cv2.line(
            output,
            (int(pose_data.hip_center[0]), int(pose_data.hip_center[1])),
            (int(pose_data.knee_center[0]), int(pose_data.knee_center[1])),
            (200, 200, 200),
            2,
        )

    angle_text = "N/A" if frame_result.angle is None else f"{frame_result.angle:.1f}"
    cv2.putText(output, f"Angle: {angle_text}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(output, f"State: {frame_result.state}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(output, f"Count: {frame_result.count}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    if frame_result.in_cycle_hands_violation:
        # 该提示表示“当前动作周期已触发手部违规”。
        cv2.putText(output, "Cycle flag: Hands off head", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    return output
