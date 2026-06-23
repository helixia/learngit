"""
03 - 用 OpenVINO 模型做 YOLO 目标检测（完整流程）

学习目标：
  - 导出 YOLO -> OpenVINO
  - 使用 Ultralytics 加载 OpenVINO 模型并可视化结果
"""

from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    model_dir = root / "models" / "yolov8n_openvino_model"
    image_path = root / "assets" / "bus.jpg"
    output_dir = root / "outputs"

    if not model_dir.exists():
        print("请先运行: python scripts/export_yolo.py")
        return

    model = YOLO(str(model_dir))
    results = model.predict(
        source=str(image_path),
        save=True,
        project=str(output_dir),
        name="yolo_openvino",
        exist_ok=True,
        verbose=False,
    )

    result = results[0]
    print(f"检测到 {len(result.boxes)} 个目标:")
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        name = result.names[cls_id]
        print(f"  - {name}: {conf:.2f}")

    print(f"\n结果已保存至: {output_dir / 'yolo_openvino'}")


if __name__ == "__main__":
    main()
