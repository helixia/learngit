"""导出 YOLOv8n 为 OpenVINO 格式，并下载示例图片。"""

import urllib.request
from pathlib import Path

from ultralytics import YOLO


def download_sample_image(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    url = "https://ultralytics.com/images/bus.jpg"
    print(f"下载示例图片: {url}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models" / "yolov8n_openvino_model"
    assets_dir = root / "assets"

    download_sample_image(assets_dir / "bus.jpg")

    print("正在导出 YOLOv8n -> OpenVINO（首次运行会下载权重，约 6MB）...")
    model = YOLO("yolov8n.pt")
    model.export(format="openvino", imgsz=640)

    # Ultralytics 默认导出到当前目录，移动到项目 models 目录
    exported = Path("yolov8n_openvino_model")
    if exported.exists():
        if model_dir.exists():
            import shutil

            shutil.rmtree(model_dir)
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        exported.rename(model_dir)
        print(f"模型已保存至: {model_dir}")
    else:
        print(f"模型目录: {model_dir}")


if __name__ == "__main__":
    main()
