"""项目名称：基于深度学习的智能仰卧起坐计数与动作规范检测系统

作者信息：李国敬

GitHub：liguojing112

创建日期：2026/3/27

许可证：MIT"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def ensure_output_dir(output_dir: Path) -> None:
    """确保输出目录存在。

    Parameters
    ----------
    output_dir:
        结果文件输出目录；若不存在则自动创建。
    """
    output_dir.mkdir(parents=True, exist_ok=True)


def save_json_report(report_data: Dict[str, Any], output_path: Path) -> Path:
    """保存 JSON 分析报告。

    Parameters
    ----------
    report_data:
        需要序列化到 JSON 的报告内容。
    output_path:
        JSON 文件完整路径。

    Returns
    -------
    Path
        实际写入的 JSON 路径，便于上层直接返回给界面下载组件。
    """
    output_path.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
