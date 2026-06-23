# OpenVINO 学习与实践指南

从零开始学习 Intel OpenVINO，并通过可运行的示例完成「安装 → 模型转换 → 推理 → 优化」全流程。

## 环境要求

- Python 3.9+
- Intel CPU（本教程在 CPU 上运行；有 iGPU/Arc/NPU 时可切换设备）
- 约 500MB 磁盘空间（含 YOLOv8n 权重）

## 快速开始

```bash
cd openvino-learn
pip install -r requirements.txt

# 1. 导出模型 + 下载示例图片
python scripts/export_yolo.py

# 2. 按顺序运行示例
python examples/01_device_and_model_info.py
python examples/02_basic_inference.py
python examples/03_yolo_openvino.py
python examples/04_async_inference.py
```

---

## 学习路线

### 第一阶段：基础概念（1～2 天）

| 概念 | 说明 |
|------|------|
| **OpenVINO Runtime** | 推理引擎，负责加载模型并在硬件上执行 |
| **IR 格式** | `.xml`（结构）+ `.bin`（权重），传统中间表示 |
| **OV 模型** | 2023.1+ 可直接保存为 `.xml`，也兼容 ONNX 直接推理 |
| **Core** | 入口对象，管理设备与模型编译 |
| **compile_model** | 将模型编译为针对特定设备的可执行图 |
| **InferRequest** | 单次推理请求，同步或异步执行 |

**核心 API 三步走：**

```python
import openvino as ov

core = ov.Core()
model = core.read_model("model.xml")          # 读取模型
compiled = core.compile_model(model, "CPU")   # 编译到设备
result = compiled([input_data])                 # 推理
```

**官方文档：**
- 概览：https://docs.openvino.ai/2024/get-started/learn-openvino.html
- Python API：https://docs.openvino.ai/2024/api/ie_python_api/_autosummary/openvino.html

---

### 第二阶段：模型转换（2～3 天）

OpenVINO 支持多种来源：

| 框架 | 转换方式 |
|------|---------|
| PyTorch | `torch.onnx.export` → `ov.convert_model(onnx_path)` |
| ONNX | 直接 `core.read_model("model.onnx")` |
| TensorFlow | `ov.convert_model("saved_model/")` |
| YOLO (Ultralytics) | `yolo export format=openvino`（最简单） |

**方式 A：Ultralytics 一键导出（推荐入门）**

```bash
yolo export model=yolov8n.pt format=openvino imgsz=640
```

**方式 B：Python API 转换 ONNX**

```python
import openvino as ov

ov_model = ov.convert_model("model.onnx")
ov.save_model(ov_model, "model.xml")
```

**方式 C：命令行 Model Converter（旧版 mo，仍可用）**

```bash
mo --input_model model.onnx --output_dir ./output
```

**练习：** 运行 `scripts/export_yolo.py`，用 Netron 打开 `models/yolov8n_openvino_model/yolov8n.xml` 观察网络结构：https://netron.app

---

### 第三阶段：推理实战（3～5 天）

#### 3.1 选择推理设备

```python
core = ov.Core()
print(core.available_devices)  # ['CPU', 'GPU', ...]

compiled = core.compile_model(model, "CPU")   # 通用
compiled = core.compile_model(model, "GPU")   # Intel 核显 / 独显
compiled = core.compile_model(model, "NPU")   # Intel AI Boost（Meteor Lake+）
```

#### 3.2 性能模式

```python
config = {"PERFORMANCE_HINT": "LATENCY"}    # 低延迟（单帧）
config = {"PERFORMANCE_HINT": "THROUGHPUT"} # 高吞吐（批处理/多路流）
compiled = core.compile_model(model, "CPU", config)
```

#### 3.3 预处理

模型通常要求 **NCHW、float32、归一化到 [0,1]**。YOLO 还需要 letterbox 缩放，见 `examples/02_basic_inference.py`。

#### 3.4 异步推理

多路摄像头场景用 `AsyncInferQueue`，见 `examples/04_async_inference.py`。

---

### 第四阶段：模型优化（5～7 天）

#### 4.1 INT8 量化（最重要）

量化可将模型体积和推理时间大幅压缩，精度损失通常 < 2%。

**NNCF 量化（推荐）：**

```python
import nncf
import openvino as ov

model = ov.Core().read_model("model.xml")
calibration_dataset = ...  # 100～300 张代表性图片

quantized = nncf.quantize(model, calibration_dataset)
ov.save_model(quantized, "model_int8.xml")
```

**Ultralytics 导出 INT8：**

```bash
yolo export model=yolov8n.pt format=openvino int8=True
```

#### 4.2 其他优化手段

| 手段 | 工具 | 适用场景 |
|------|------|---------|
| 剪枝 | NNCF | 减小模型体积 |
| 知识蒸馏 | 自定义训练 | 小模型逼近大模型 |
| 动态 shape | `reshape` API | 输入尺寸不固定 |
| 多模型流水线 | OpenVINO GenAI / Pipeline | 检测 + 分类串联 |

---

### 第五阶段：部署（按需）

| 场景 | 方案 |
|------|------|
| 嵌入式 / 边缘 | 直接集成 OpenVINO Runtime C++/Python |
| 微服务 | [OpenVINO Model Server (OVMS)](https://docs.openvino.ai/2024/model-server/ovms_docs_demo_guide.html) |
| 容器化 | `openvino/ubuntu22_runtime` Docker 镜像 |
| 与 GStreamer 集成 | gvadetect 等插件（视频分析流水线） |

---

## 项目结构

```
openvino-learn/
├── README.md                 # 本指南
├── requirements.txt
├── scripts/
│   └── export_yolo.py        # 导出 YOLO + 下载示例图
├── examples/
│   ├── 01_device_and_model_info.py   # 设备与模型信息
│   ├── 02_basic_inference.py         # 原生 API 推理
│   ├── 03_yolo_openvino.py           # YOLO 完整检测
│   └── 04_async_inference.py         # 异步推理
├── models/                   # 运行 export 后生成
└── assets/                   # 示例图片
```

---

## 常见问题

**Q: 没有 GPU 选项？**  
A: 需安装 Intel 显卡驱动和 `intel-opencl-icd`。纯 CPU 推理完全可用。

**Q: OpenVINO 和 ONNX Runtime 怎么选？**  
A: Intel 硬件优先 OpenVINO；跨平台或 NVIDIA GPU 用 ONNX Runtime / TensorRT。

**Q: 旧代码里的 `openvino.runtime` 还能用吗？**  
A: 2024.x 推荐 `import openvino as ov`，旧 API 仍兼容但建议迁移。

**Q: 如何 benchmark 性能？**  
A: 使用 `benchmark_app`（随 openvino-dev 安装）：

```bash
benchmark_app -m models/yolov8n_openvino_model/yolov8n.xml -d CPU
```

---

## 推荐学习资源

1. **官方 Notebooks**（最系统）：https://github.com/openvinotoolkit/openvino_notebooks
2. **Ultralytics OpenVINO 集成**：https://docs.ultralytics.com/integrations/openvino/
3. **NNCF 量化文档**：https://docs.openvino.ai/2024/openvino-workflow/model-optimization-guide/quantizing-models-post-training.html
4. **C++ 部署示例**：https://github.com/openvinotoolkit/openvino/tree/master/samples/cpp

---

## 下一步练习建议

1. 用自己的 ONNX 模型替换 YOLO，跑通 `02_basic_inference.py`
2. 准备 100 张校准图片，尝试 INT8 量化并对比速度与精度
3. 用 OpenCV 读取摄像头，实现实时检测
4. 阅读 `openvino_notebooks` 中的 `001-hello-world` 和 `002-openvino-api` notebook
