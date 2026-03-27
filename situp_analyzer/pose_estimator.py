"""项目名称：基于深度学习的智能仰卧起坐计数与动作规范检测系统

作者信息：李国敬

GitHub：liguojing112

创建日期：2026/3/27

许可证：MIT"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


Point2D = Tuple[float, float]


@dataclass
class PoseFrameData:
    """单帧姿态关键点数据。

    所有坐标均为图像像素坐标系（左上角为原点，x 向右，y 向下）。
    当关键点不可见或置信度不足时，对应字段为 ``None``。
    """

    shoulder_center: Optional[Point2D]
    hip_center: Optional[Point2D]
    knee_center: Optional[Point2D]
    wrist_left: Optional[Point2D]
    wrist_right: Optional[Point2D]
    nose: Optional[Point2D]
    visibility_ok: bool


class PoseEstimator:
    """MediaPipe Pose 封装器。

    提供统一的 ``estimate`` 接口，将 OpenCV 的 BGR 帧转换为
    业务逻辑需要的关键点结构，隐藏底层模型调用细节。
    """

    def __init__(self, min_visibility: float = 0.5) -> None:
        """初始化姿态估计器。

        Parameters
        ----------
        min_visibility:
            关键点可见性阈值。低于此值的关键点会被过滤为 None，
            防止低质量点污染后续角度与违规判断。
        """
        self.min_visibility = min_visibility
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self) -> None:
        """释放 MediaPipe 内部资源。"""
        self.pose.close()

    def _get_landmark_xy(
        self,
        landmarks: list,
        index: int,
        width: int,
        height: int,
    ) -> Optional[Point2D]:
        """将标准化关键点坐标转换为像素坐标。

        Parameters
        ----------
        landmarks:
            MediaPipe 返回的关键点列表。
        index:
            目标关键点下标。
        width, height:
            当前帧尺寸。

        Returns
        -------
        Optional[Point2D]
            若可见性满足阈值，返回像素坐标；否则返回 None。
        """
        landmark = landmarks[index]
        if landmark.visibility < self.min_visibility:
            return None
        return float(landmark.x * width), float(landmark.y * height)

    @staticmethod
    def _average_point(point_a: Optional[Point2D], point_b: Optional[Point2D]) -> Optional[Point2D]:
        """计算两个点的中点。

        用于将左右侧关键点合并成中心点（肩中心、髋中心、膝中心）。
        当侧视场景下仅有单侧点可见时，退化为该单侧点，提升鲁棒性。
        """
        if point_a is None and point_b is None:
            return None
        if point_a is None:
            return point_b
        if point_b is None:
            return point_a
        return (point_a[0] + point_b[0]) / 2.0, (point_a[1] + point_b[1]) / 2.0

    def estimate(self, frame_bgr: np.ndarray) -> PoseFrameData:
        """从单帧图像提取分析所需关键点。

        Parameters
        ----------
        frame_bgr:
            OpenCV 读取的 BGR 图像帧。

        Returns
        -------
        PoseFrameData
            包含中心关键点、手腕、鼻子及可见性标记的数据结构。
        """
        height, width, _ = frame_bgr.shape
        # MediaPipe 输入要求 RGB，因此需要先做颜色空间转换。
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(frame_rgb)

        if result.pose_landmarks is None:
            # 未检测到人体时返回空结构，上层会做跳帧处理。
            return PoseFrameData(None, None, None, None, None, None, False)

        landmarks = result.pose_landmarks.landmark
        idx = self.mp_pose.PoseLandmark

        left_shoulder = self._get_landmark_xy(landmarks, idx.LEFT_SHOULDER.value, width, height)
        right_shoulder = self._get_landmark_xy(landmarks, idx.RIGHT_SHOULDER.value, width, height)
        left_hip = self._get_landmark_xy(landmarks, idx.LEFT_HIP.value, width, height)
        right_hip = self._get_landmark_xy(landmarks, idx.RIGHT_HIP.value, width, height)
        left_knee = self._get_landmark_xy(landmarks, idx.LEFT_KNEE.value, width, height)
        right_knee = self._get_landmark_xy(landmarks, idx.RIGHT_KNEE.value, width, height)
        left_wrist = self._get_landmark_xy(landmarks, idx.LEFT_WRIST.value, width, height)
        right_wrist = self._get_landmark_xy(landmarks, idx.RIGHT_WRIST.value, width, height)
        nose = self._get_landmark_xy(landmarks, idx.NOSE.value, width, height)

        shoulder_center = self._average_point(left_shoulder, right_shoulder)
        hip_center = self._average_point(left_hip, right_hip)
        knee_center = self._average_point(left_knee, right_knee)

        # 计数核心仅依赖肩/髋/膝三点。手腕用于违规检测，允许缺失。
        required_points = [shoulder_center, hip_center, knee_center]
        visibility_ok = all(point is not None for point in required_points)

        return PoseFrameData(
            shoulder_center=shoulder_center,
            hip_center=hip_center,
            knee_center=knee_center,
            wrist_left=left_wrist,
            wrist_right=right_wrist,
            nose=nose,
            visibility_ok=visibility_ok,
        )
