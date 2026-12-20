"""
download_models.py
------------------
One-time helper to fetch the open-source local model weights into `./models/`.
The main app (`app.py`) NEVER connects to the internet or auto-downloads models.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"

MODELS = {
    "yolo11s-seg.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt",
    "yolo11s-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt",
    "anime_face_yolov8.pt": "https://huggingface.co/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_s/model.pt",
    "lbpcascade_animeface.xml": "https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml",
}


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        dest = MODELS_DIR / filename
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[已存在] {filename}")
            continue
        print(f"[下载中] {filename} ...")
        urllib.request.urlretrieve(url, str(dest))
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[完成]   {filename} ({size_mb:.2f} MB)")
    print("\n全部模型已就绪，现在可以完全断网离线运行 python app.py 了！")


if __name__ == "__main__":
    main()
