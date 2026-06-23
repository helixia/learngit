"""
01 - 认识 OpenVINO 运行环境与模型结构

学习目标：
  - 查看可用推理设备
  - 读取 .xml/.bin 模型并查看输入输出信息
"""

from pathlib import Path

import openvino as ov


def main() -> None:
    core = ov.Core()
    print("=" * 50)
    print("可用推理设备:", core.available_devices)

    for device in core.available_devices:
        full_name = core.get_property(device, "FULL_DEVICE_NAME")
        print(f"  [{device}] {full_name}")

    model_dir = Path(__file__).resolve().parent.parent / "models" / "yolov8n_openvino_model"
    xml_path = model_dir / "yolov8n.xml"

    if not xml_path.exists():
        print("\n模型尚未导出，请先运行: python scripts/export_yolo.py")
        return

    model = core.read_model(str(xml_path))
    print("\n" + "=" * 50)
    print("模型输入:")
    for i, input_layer in enumerate(model.inputs):
        print(f"  [{i}] name={input_layer.get_any_name()}, shape={input_layer.partial_shape}")

    print("\n模型输出:")
    for i, output_layer in enumerate(model.outputs):
        try:
            name = output_layer.get_any_name()
        except RuntimeError:
            name = "(unnamed)"
        print(f"  [{i}] name={name}, shape={output_layer.partial_shape}")


if __name__ == "__main__":
    main()
