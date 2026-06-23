"""
02 - 原生 OpenVINO API 推理（不依赖 Ultralytics 封装）

学习目标：
  - read_model -> compile_model -> infer 的标准流程
  - 理解 NCHW 输入格式与预处理
"""

from pathlib import Path

import cv2
import numpy as np
import openvino as ov


def preprocess(image_path: str, input_size: int = 640) -> tuple[np.ndarray, tuple[int, int]]:
    """Letterbox 预处理，返回 NCHW float32 张量。"""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")

    h, w = image.shape[:2]
    scale = min(input_size / h, input_size / w)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    tensor = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(tensor, axis=0), (h, w)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    model_path = root / "models" / "yolov8n_openvino_model" / "yolov8n.xml"
    image_path = root / "assets" / "bus.jpg"

    if not model_path.exists():
        print("请先运行: python scripts/export_yolo.py")
        return

    core = ov.Core()
    compiled = core.compile_model(core.read_model(str(model_path)), "CPU")

    input_tensor, orig_size = preprocess(str(image_path))
    output = compiled([input_tensor])[compiled.output(0)]

    print(f"输入 shape: {input_tensor.shape}")
    print(f"输出 shape: {output.shape}")
    print(f"原始图片尺寸: {orig_size[1]}x{orig_size[0]}")
    print("\n推理成功！输出为 YOLO 检测头原始张量，后处理见 03_yolo_openvino.py")


if __name__ == "__main__":
    main()
