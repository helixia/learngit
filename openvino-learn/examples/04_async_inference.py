"""
04 - 异步推理（适合多路视频流 / 高吞吐场景）

学习目标：
  - 使用 AsyncInferQueue 并发提交推理请求
  - 理解 callback 回调机制
"""

import time
from pathlib import Path

import numpy as np
import openvino as ov


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    model_path = root / "models" / "yolov8n_openvino_model" / "yolov8n.xml"

    if not model_path.exists():
        print("请先运行: python scripts/export_yolo.py")
        return

    core = ov.Core()
    compiled = core.compile_model(core.read_model(str(model_path)), "CPU")
    input_layer = compiled.input(0)

    dummy_input = np.random.rand(*input_layer.shape).astype(np.float32)
    num_requests = 8
    results: list[tuple[int, float]] = []

    def callback(request: ov.InferRequest, user_data: int) -> None:
        output = request.get_output_tensor(0).data
        results.append((user_data, output.shape[-1]))

    queue = ov.AsyncInferQueue(compiled, num_requests)
    queue.set_callback(callback)

    start = time.perf_counter()
    for i in range(num_requests):
        queue.start_async({input_layer: dummy_input}, userdata=i)
    queue.wait_all()
    elapsed = time.perf_counter() - start

    print(f"异步推理 {num_requests} 次，总耗时: {elapsed * 1000:.1f} ms")
    print(f"平均每次: {elapsed / num_requests * 1000:.1f} ms")
    print(f"回调收到 {len(results)} 个结果")


if __name__ == "__main__":
    main()
