# OpenVINO 2026 中文学习文档

> 基于 [OpenVINO 2026 官方文档](https://docs.openvino.ai/2026/documentation.html) 整理  
> 当前版本：**OpenVINO 2026.2**  
> 文档用途：系统学习 OpenVINO 工具包的核心概念、工作流程与实践路径

---

## 目录

1. [什么是 OpenVINO](#1-什么是-openvino)
2. [四大核心工具包](#2-四大核心工具包)
3. [核心特性一览](#3-核心特性一览)
4. [安装与环境配置](#4-安装与环境配置)
5. [AI 工作流总览](#5-ai-工作流总览)
6. [模型准备与格式转换](#6-模型准备与格式转换)
7. [模型优化（NNCF）](#7-模型优化nncf)
8. [推理流水线实战](#8-推理流水线实战)
9. [推理设备与性能优化](#9-推理设备与性能优化)
10. [部署方案](#10-部署方案)
11. [生成式 AI（GenAI）](#11-生成式-ai-genai)
12. [Physical AI（物理智能）](#12-physical-ai物理智能)
13. [API 参考与扩展机制](#13-api-参考与扩展机制)
14. [安全与模型保护](#14-安全与模型保护)
15. [推荐学习路径](#15-推荐学习路径)
16. [常用资源链接](#16-常用资源链接)

---

## 1. 什么是 OpenVINO

**OpenVINO**（Open Visual Inference and Neural network Optimization，开放视觉推理与神经网络优化）是 Intel 主导开发的开源 AI 推理工具包，用于**优化、加速和部署**深度学习模型。

### 1.1 核心定位

| 维度 | 说明 |
|------|------|
| 目标 | 简化深度学习模型的集成与部署 |
| 硬件 | 深度优化 Intel 硬件：CPU（x86/Arm）、GPU、NPU |
| 平台 | 云、AI PC、边缘设备、Physical AI（机器人） |
| 模型类型 | 传统 AI 模型 + 生成式 AI 模型 |
| 框架支持 | PyTorch、TensorFlow、TensorFlow Lite、ONNX、PaddlePaddle、JAX/Flax（实验性） |

### 1.2 典型应用场景

- 图像分类、目标检测、语义分割
- 语音识别与合成
- 大语言模型（LLM）推理
- 机器人策略（VLA 模型）部署
- 微服务化 AI 推理（通过 Model Server）

---

## 2. 四大核心工具包

OpenVINO 2026 将能力拆分为四个主要工具，覆盖不同部署需求：

```
┌─────────────────────────────────────────────────────────────┐
│                    OpenVINO 2026 生态                        │
├──────────────┬──────────────┬──────────────┬────────────────┤
│ OpenVINO     │ OpenVINO     │ OpenVINO     │ OpenVINO       │
│ Base Package │ GenAI        │ Physical AI  │ Model Server   │
├──────────────┼──────────────┼──────────────┼────────────────┤
│ 传统 AI 模型 │ 生成式 AI    │ 机器人 VLA   │ 远程推理服务   │
│ 推理与部署   │ LLM/VLM 等   │ 策略部署     │ REST/gRPC API  │
└──────────────┴──────────────┴──────────────┴────────────────┘
```

| 工具包 | 用途 | 文档入口 |
|--------|------|----------|
| **OpenVINO Base Package** | 运行和部署传统 AI 模型 | [工作流文档](https://docs.openvino.ai/2026/openvino-workflow.html) |
| **OpenVINO GenAI** | 运行和部署生成式 AI 模型 | [GenAI 工作流](https://docs.openvino.ai/2026/openvino-workflow-generative.html) |
| **OpenVINO Physical AI** | 在机器人上部署 VLA 模型 | [Physical AI](https://docs.openvino.ai/2026/physical-ai.html) |
| **OpenVINO Model Server** | 服务端推理，支持 REST/gRPC | [Model Server](https://docs.openvino.ai/2026/model-server/ovms_what_is_openvino_model_server.html) |

---

## 3. 核心特性一览

### 3.1 易集成

- **多框架支持**：直接加载 TensorFlow、ONNX、PaddlePaddle 等格式，或转换为 OpenVINO IR
- **PyTorch 深度集成**：通过 `torch.compile` 一行代码启用 OpenVINO 后端
- **GenAI 开箱即用**：OpenVINO GenAI 提供 LLM 专用接口
- **多语言 API**：Python（功能最全）、C++（完整 API）、C、Node.js（早期开发中）
- **开源可扩展**：可自定义算子和推理加速器

### 3.2 部署能力

- **本地或远程**：Runtime 本地推理，或 Model Server 远程推理
- **一次编写，随处部署**：AUTO 设备选择模式实现跨平台部署
- **轻量级**：最小外部依赖，支持自定义编译进一步减小体积
- **快速启动**：CPU 先行推理降低首帧延迟，模型编译结果可缓存

### 3.3 性能

- **NNCF 模型压缩**：剪枝、稀疏化、量化、权重压缩
- **Intel 硬件深度优化**：数百个模型的性能基准已验证
- **Performance Hints**：高层性能预设（延迟优先 / 吞吐量优先）

---

## 4. 安装与环境配置

### 4.1 安装方式概览

| 方式 | 适用场景 | 命令/说明 |
|------|----------|-----------|
| **PyPI（推荐快速上手）** | Python 开发 | `pip install openvino` |
| **Archive 压缩包** | Linux/Windows/macOS 完整安装 | 下载后解压到 `/opt/intel/openvino_2026` |
| **Conda** | 科学计算环境 | `conda install -c conda-forge openvino` |
| **Docker** | 容器化部署 | 官方 Docker 镜像 |
| **源码编译** | 自定义平台 | [GitHub 构建说明](https://github.com/openvinotoolkit/openvino) |

### 4.2 PyPI 快速安装（最简方式）

```bash
# 创建虚拟环境（推荐）
python -m venv openvino_env
source openvino_env/bin/activate   # Linux/macOS
# openvino_env\Scripts\activate    # Windows

# 安装 OpenVINO Runtime
pip install openvino

# 安装 GenAI 扩展（如需 LLM 推理）
pip install openvino-genai

# 安装模型优化工具（如需压缩/量化）
pip install nncf
```

### 4.3 Archive 安装后配置环境（Linux）

```bash
# 解压后配置环境变量（每次新终端需执行）
source /opt/intel/openvino_2026/setupvars.sh

# 安装 Python 依赖
pip install -r /opt/intel/openvino_2026/python/requirements.txt
```

### 4.4 版本说明

- **2026.2**：当前开发版本（本文档对应版本）
- **2024.6**：长期维护（LTS）版本
- GenAI 集成请参考：[OpenVINO GenAI 安装文档](https://docs.openvino.ai/2026/get-started/install-openvino.html)

---

## 5. AI 工作流总览

OpenVINO 提供两条主要工作流：

### 5.1 便捷工作流（开发/原型）

```
获取模型 → 直接 compile_model() → 推理
              ↑
        自动隐式转换（ONNX/TF 等）
```

适合快速验证，但性能和稳定性略低，优化选项较少。

### 5.2 性能工作流（生产推荐）

```
获取模型 → convert_model() → save_model(IR) → 优化(NNCF) → compile_model() → 推理
```

显式转换为 OpenVINO IR，获得最佳性能和最低首帧延迟。

### 5.3 核心 API 函数对照

| 函数 | 作用 | 支持格式 | 语言 |
|------|------|----------|------|
| `read_model()` | 从文件创建 `ov.Model` | IR、ONNX、TF、TFLite、Paddle | Python/C++/C |
| `compile_model()` | 创建 `ov.CompiledModel` | 同上（自动转换） | Python/C++/C |
| `convert_model()` | 框架对象 → `ov.Model` | ONNX、TF、TFLite、Paddle、PyTorch | **仅 Python** |
| `save_model()` | 保存为 OpenVINO IR | — | **仅 Python** |

### 5.3 模型三种表示形式

```
磁盘文件          内存对象（未编译）       内存对象（已编译）
─────────        ─────────────────       ─────────────────
.xml + .bin  →   ov.Model            →   ov.CompiledModel
.onnx            （可 reshape/量化）      （绑定设备，可推理）
.pb / .tflite
.pdmodel
```

---

## 6. 模型准备与格式转换

### 6.1 支持的模型格式

| 格式 | 文件类型 | 直接推理 | 需 convert_model |
|------|----------|----------|-----------------|
| OpenVINO IR | `.xml` + `.bin` | ✅ | ❌ |
| ONNX | `.onnx` | ✅（自动转换） | 可选 |
| TensorFlow | `.pb` | ✅（自动转换） | 可选 |
| TensorFlow Lite | `.tflite` | ✅（自动转换） | 可选 |
| PaddlePaddle | `.pdmodel` | ✅（自动转换） | 可选 |
| PyTorch | `.pt` / 内存对象 | ❌ | ✅（仅 Python API） |
| JAX/Flax | — | ❌ | ✅（实验性，仅 Python） |

### 6.2 Python API 转换示例

#### PyTorch（Torchvision ResNet50）

```python
import openvino as ov
import torch
from torchvision.models import resnet50

model = resnet50(weights='DEFAULT')
input_data = torch.rand(1, 3, 224, 224)

# 转换为 OpenVINO 模型
ov_model = ov.convert_model(model, example_input=input_data)

# 方式一：保存为 IR（生产推荐）
ov.save_model(ov_model, 'resnet50.xml')

# 方式二：直接编译推理（快速验证）
compiled_model = ov.compile_model(ov_model)
result = compiled_model(input_data)
```

#### Hugging Face Transformers（BERT）

```python
from transformers import BertTokenizer, BertModel
import openvino as ov

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained("bert-base-uncased")
text = "Hello OpenVINO!"
encoded_input = tokenizer(text, return_tensors='pt')

ov_model = ov.convert_model(model, example_input={**encoded_input})
ov.save_model(ov_model, 'bert.xml')
```

#### TensorFlow（Keras ResNet50）

```python
import tensorflow as tf
import openvino as ov
import numpy as np

tf_model = tf.keras.applications.ResNet50(weights="imagenet")
ov_model = ov.convert_model(tf_model)
ov.save_model(ov_model, 'resnet50_tf.xml')

compiled_model = ov.compile_model(ov_model)
input_data = np.random.rand(1, 224, 224, 3)
result = compiled_model(input_data)
```

#### ONNX

```python
import openvino as ov
import numpy as np

ov_model = ov.convert_model('model.onnx')
ov.save_model(ov_model, 'model.xml')
```

### 6.3 命令行转换（ovc）

`ovc` 工具等价于 `convert_model()` + `save_model()` 的组合：

```bash
# ONNX → OpenVINO IR
ovc model.onnx --output_model model

# TensorFlow → OpenVINO IR
ovc model.pb --output_model model

# 注意：PyTorch 和 JAX/Flax 不支持 ovc，需用 Python API
```

### 6.4 PyTorch 原生集成（torch.compile）

```python
import torch
import openvino.torch

model = MyPyTorchModel()
# 一行代码启用 OpenVINO 后端
optimized_model = torch.compile(model, backend="openvino")
output = optimized_model(input_tensor)
```

---

## 7. 模型优化（NNCF）

**NNCF**（Neural Network Compression Framework）是 OpenVINO 生态中的模型压缩框架，需单独安装：

```bash
pip install nncf
```

### 7.1 三种主要优化方式

| 优化方式 | 说明 | 适用场景 | 是否需要重训练 |
|----------|------|----------|----------------|
| **权重压缩（Weight Compression）** | 4-bit/8-bit 压缩 LLM 权重 | 大语言模型、VLM | ❌ |
| **训练后量化（PTQ）** | 8-bit 整数量化 | 通用 CV/NLP 模型 | ❌ |
| **训练时优化（QAT 等）** | 量化感知训练、稀疏化 | 精度要求高的场景 | ✅ |

### 7.2 推荐优化流程

```
1. 先尝试训练后量化（PTQ）—— 最简单，无需重训练
       ↓ 精度不满足
2. 使用量化感知训练（QAT）—— 精度损失更小
       ↓ LLM/VLM 场景
3. 使用权重压缩（Weight Compression）—— 显著减小模型体积
```

### 7.3 Hugging Face Optimum Intel 集成

```bash
pip install optimum[openvino] nncf
```

Optimum Intel 将 NNCF 与 Hugging Face `transformers` 库集成，支持一键压缩和 OpenVINO 导出。

### 7.4 优化后推理

> 使用 NNCF 优化后的模型，推理代码**无需任何修改**，直接走标准 OpenVINO 推理流程。

---

## 8. 推理流水线实战

OpenVINO Runtime 推理遵循固定的 7 步流程：

```
┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐
│ 1. Core  │ → │ 2. Compile   │ → │ 3. InferReq  │ → │ 4. Input │
└──────────┘   └──────────────┘   └──────────────┘   └──────────┘
                                                              ↓
┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐
│ 7. Build │ ← │ 6. Output    │ ← │ 5. Infer     │ ← │  Set     │
└──────────┘   └──────────────┘   └──────────────┘   └──────────┘
```

### 8.1 完整 Python 推理示例

```python
import openvino as ov
import numpy as np

# Step 1: 创建 Core
core = ov.Core()

# Step 2: 编译模型（AUTO 自动选择最优设备）
compiled_model = core.compile_model("model.xml", "AUTO")

# Step 3: 创建推理请求
infer_request = compiled_model.create_infer_request()

# Step 4: 设置输入
input_data = np.random.rand(1, 3, 224, 224).astype(np.float32)
input_tensor = ov.Tensor(input_data)
infer_request.set_input_tensor(input_tensor)

# Step 5: 执行推理（异步）
infer_request.start_async()
infer_request.wait()

# Step 6: 获取输出
output = infer_request.get_output_tensor()
output_buffer = output.data
print("推理结果 shape:", output_buffer.shape)
```

### 8.2 C++ 推理骨架

```cpp
#include <openvino/openvino.hpp>

int main() {
    ov::Core core;
    ov::CompiledModel compiled_model = core.compile_model("model.xml", "AUTO");
    ov::InferRequest infer_request = compiled_model.create_infer_request();

    // 设置输入、执行推理、获取输出...
    infer_request.infer();

    auto output = infer_request.get_output_tensor();
    const float* data = output.data<const float>();
    return 0;
}
```

### 8.3 CMake 构建配置

```cmake
cmake_minimum_required(VERSION 3.10)
set(CMAKE_CXX_STANDARD 17)

find_package(OpenVINO REQUIRED)

add_executable(my_app src/main.cpp)
target_link_libraries(my_app PRIVATE openvino::runtime)
```

```bash
mkdir build && cd build
cmake ../project
cmake --build .
```

### 8.4 同步 vs 异步推理

| 方式 | API | 适用场景 |
|------|-----|----------|
| 同步 | `infer_request.infer()` | 单请求、低延迟 |
| 异步 | `start_async()` + `wait()` | 多请求并行、高吞吐量 |

---

## 9. 推理设备与性能优化

### 9.1 支持的推理设备

| 设备 | 标识符 | 说明 |
|------|--------|------|
| CPU | `"CPU"` | x86 和 Arm 处理器 |
| GPU | `"GPU"` / `"GPU.0"` / `"GPU.1"` | Intel 集成/独立显卡 |
| NPU | `"NPU"` | Intel AI 加速器 |

### 9.2 自动化推理模式

| 模式 | 标识符 | 说明 |
|------|--------|------|
| 自动设备选择 | `"AUTO"` | 自动选择最优设备，推荐默认使用 |
| 异构执行 | `"HETERO"` | 跨不同设备类型分配计算 |
| 多设备并行 | `"MULTI"` | 多设备同时推理 |
| 自动批处理 | Auto-batching | 自动合并推理请求提升吞吐量 |

```python
import openvino as ov

core = ov.Core()

# 查看可用设备
print(core.available_devices)  # 例如: ['CPU', 'GPU.0', 'GPU.1']

# 自动选择设备
compiled = core.compile_model("model.xml", "AUTO")

# 指定 GPU
compiled = core.compile_model("model.xml", "GPU")

# 异构执行：CPU + GPU
compiled = core.compile_model("model.xml", "HETERO:GPU,CPU")
```

### 9.3 Performance Hints 性能预设

```python
# 延迟优先（默认，适合实时应用）
compiled = core.compile_model(
    "model.xml", "AUTO",
    {"PERFORMANCE_HINT": "LATENCY"}
)

# 吞吐量优先（适合批处理/服务端）
compiled = core.compile_model(
    "model.xml", "AUTO",
    {"PERFORMANCE_HINT": "THROUGHPUT"}
)
```

### 9.4 其他运行时优化

| 特性 | 说明 |
|------|------|
| **Automatic Batching** | 自动合并多个推理请求 |
| **Dynamic Shapes** | 支持动态输入尺寸 |
| **模型缓存** | 编译结果缓存，加速应用启动 |
| **Benchmark Tool** | 性能基准测试工具 |
| **Async API** | 并行多个推理请求 |

---

## 10. 部署方案

OpenVINO 提供三种主要部署路径：

### 10.1 方案对比

| 方案 | 适用场景 | 复杂度 | 性能 |
|------|----------|--------|------|
| **OpenVINO Runtime（本地）** | 嵌入式、桌面应用 | 低 | 高 |
| **OpenVINO Model Server（远程）** | 微服务、云/边缘集群 | 中 | 高（可扩展） |
| **torch.compile（PyTorch 原生）** | 已有 PyTorch 应用 | 最低 | 中高 |

### 10.2 本地部署（Runtime）

应用直接集成 OpenVINO Runtime，模型文件随应用分发或在本地加载。

```
应用程序 ──→ OpenVINO Runtime ──→ CPU/GPU/NPU
```

### 10.3 远程部署（Model Server）

```
客户端应用 ──REST/gRPC──→ OpenVINO Model Server ──→ 硬件加速
（任意语言）              （C++ 实现，高并发）
```

**Model Server 核心能力：**

- OpenAI 兼容 API（文本生成、Embeddings、Reranking）
- 语音生成与识别
- 图像生成与编辑
- AI Agent 支持
- gRPC 流式传输
- Docker / Kubernetes 部署
- Prometheus 指标监控
- 模型版本管理与热更新

### 10.4 PyTorch 2.0 部署

```python
import torch

model = load_my_model()
compiled = torch.compile(model, backend="openvino")
# 后续代码无需修改，PyTorch API 不变
output = compiled(input_tensor)
```

---

## 11. 生成式 AI（GenAI）

生成式 AI 模型（LLM、VLM 等）体积大、推理复杂，OpenVINO 提供三条部署路径：

### 11.1 三条路径对比

| 路径 | 推荐场景 | 依赖体积 | 语言支持 | 定制能力 |
|------|----------|----------|----------|----------|
| **OpenVINO GenAI** | 生产部署（支持的场景） | 小 | Python + C++ | 高 |
| **Optimum Intel** | 原型验证、广泛模型支持 | 大 | 仅 Python | 中 |
| **Model Server** | 云端/边缘服务化 | 中 | 客户端任意语言 | 中 |

### 11.2 OpenVINO GenAI 快速上手

```bash
pip install openvino-genai
```

```python
import openvino_genai as ov_genai

# 文本生成（具体 API 参考 GenAI Quick-start Guide）
pipe = ov_genai.LLMPipeline("path/to/model", "CPU")
result = pipe.generate("Hello, what is OpenVINO?", max_new_tokens=100)
print(result)
```

### 11.3 GenAI 专属优化能力

- **4-bit / 8-bit 权重压缩**（含 Embedding 层）
- **In-place KV-Cache**：原地更新，节省内存
- **KV-Cache 量化与封装**
- **动态 Beam Search 配置**
- **推测采样（Speculative Sampling）**
- **Stateful 模型优化**：自动将 HuggingFace 模型转为有状态形式

### 11.4 预优化模型获取

- [Hugging Face OpenVINO 模型](https://huggingface.co/models?library=openvino)：无需手动转换
- [OpenVINO Model Hub](https://docs.openvino.ai/2026/index.html)：性能基准与预优化模型

---

## 12. Physical AI（物理智能）

OpenVINO Physical AI 面向**机器人策略（Policy）部署**，支持 VLA（Vision-Language-Action）模型在真实机器人上运行。

### 12.1 部署工作流

```
导出的策略包 → InferenceModel → PolicyRuntime → Robot
```

### 12.2 Python 示例

```python
from physicalai.inference import InferenceModel
from physicalai.runtime import PolicyRuntime, SyncExecution
from physicalai.robot import SO101
from physicalai.capture import UVCCamera

# 加载模型
model = InferenceModel.load("./exports/act_policy")

# 初始化机器人与相机
robot = SO101(port="/dev/ttyACM0")
cameras = {"wrist": UVCCamera(device="/dev/video0", width=640, height=480)}

# 创建运行时并执行
runtime = PolicyRuntime(
    fps=30,
    robot=robot,
    model=model,
    cameras=cameras,
    execution=SyncExecution(mode="chunk"),
)
runtime.run(duration_s=60)
```

### 12.3 CLI 方式

```bash
physicalai run --config runtime.yaml --duration-s 60
```

---

## 13. API 参考与扩展机制

### 13.1 API 语言支持

| 语言 | 覆盖范围 | 适用场景 |
|------|----------|----------|
| **Python** | 几乎完整 | 开发、原型、数据科学 |
| **C++** | 完整 | 生产部署、高性能 |
| **C** | 基础方法 | 嵌入式、受限环境 |
| **Node.js** | 基础方法（早期） | Web/Node 服务 |

API 参考文档：[OpenVINO API Reference](https://docs.openvino.ai/2026/documentation.html)

### 13.2 OpenVINO IR 格式

OpenVINO IR 由两个文件组成：

- **`model.xml`**：模型拓扑结构（网络图）
- **`model.bin`**：模型权重（默认 FP16 压缩）

### 13.3 自定义算子扩展

当模型包含 OpenVINO 不支持的算子时，需要扩展：

```
自定义算子需求
      ↓
┌─────────────────────────────────────┐
│ 1. 定义算子语义（推理逻辑）          │
│ 2. 定义框架映射规则（转换时使用）    │
│ 3. 注册扩展到 ov.Core               │
└─────────────────────────────────────┘
```

**注册扩展示例（Python）：**

```python
import openvino as ov

core = ov.Core()

# 从代码注册自定义算子
core.add_extension(MyCustomOp)

# 从共享库加载扩展
core.add_extension("my_extension.so")
```

**扩展开发场景：**

- 模型转换 API 中转换含自定义算子的模型
- Python 应用中加载含自定义算子的 IR 或框架模型
- `benchmark_app` 等工具加载扩展

---

## 14. 安全与模型保护

### 14.1 安全考量

部署深度学习模型时需注意：

- 模型是重要知识产权，需防止未授权访问
- 边缘设备上的模型存储需加密保护
- 推理过程中的数据安全

### 14.2 加密模型加载流程

OpenVINO 本身不提供加密功能，需借助第三方工具（如 OpenSSL）：

```
加密模型文件（.xml + .bin）
        ↓ 应用层解密
临时内存缓冲区
        ↓
core.read_model(解密后的字符串, weights_tensor)
        ↓
正常推理流程
```

```python
import openvino as ov

core = ov.Core()

# 从内存加载解密后的模型
model = core.read_model(
    decrypted_xml_string,
    ov.Tensor(ov.element.u8, {weights_size}, weights_data)
)
compiled = core.compile_model(model, "CPU")
```

### 14.3 硬件级保护

- **Intel SGX**（Software Guard Extensions）：保护解密密钥，绑定到特定设备

---

## 15. 推荐学习路径

### 15.1 初学者路径（1-2 周）

```
第 1 步：快速体验（无需安装）
  └─ 在线 Quick Start 示例（单目深度估计）
     https://docs.openvino.ai/2026/get-started.html

第 2 步：安装 OpenVINO
  └─ pip install openvino
  └─ 验证：python -c "import openvino; print(openvino.__version__)"

第 3 步：Hello World 教程
  └─ Jupyter Notebook: Hello Image Classification
  └─ OpenVINO Runtime API Tutorial

第 4 步：转换并推理自己的模型
  └─ 选择 PyTorch 或 ONNX 模型
  └─ convert_model() → save_model() → compile_model() → 推理

第 5 步：探索设备选择
  └─ 尝试 AUTO / CPU / GPU
  └─ 使用 hello_query_device 查看可用设备
```

### 15.2 进阶路径

```
模型优化
  └─ pip install nncf
  └─ 训练后量化（PTQ）实验
  └─ Hugging Face Optimum Intel 集成

性能调优
  └─ Performance Hints（LATENCY / THROUGHPUT）
  └─ Benchmark Tool 性能测试
  └─ Async API 并行推理

部署
  └─ C++ 应用集成（CMake + OpenVINO Runtime）
  └─ OpenVINO Model Server 部署
  └─ Docker 容器化
```

### 15.3 GenAI 专项路径

```
第 1 步：pip install openvino-genai
第 2 步：阅读 GenAI Quick-start Guide [PDF]
第 3 步：从 Hugging Face 下载预优化 OpenVINO 模型
第 4 步：运行 LLM 文本生成示例
第 5 步：尝试 NNCF 权重压缩
第 6 步：Model Server 部署 LLM 服务
```

### 15.4 交互式教程清单

| 教程 | 内容 |
|------|------|
| Hello Image Classification | 图像分类基础 |
| OpenVINO Runtime API Tutorial | Python API 详解 |
| Convert TensorFlow Models | TF 模型转换 |
| Convert PyTorch Models | PyTorch 模型转换 |
| Quantization-Aware Training | QAT 量化训练 |
| Model Optimization Guide | 模型优化指南 |

---

## 16. 常用资源链接

### 官方文档

| 资源 | 链接 |
|------|------|
| 文档首页 | https://docs.openvino.ai/2026/index.html |
| 参考文档 | https://docs.openvino.ai/2026/documentation.html |
| 快速入门 | https://docs.openvino.ai/2026/get-started.html |
| 安装指南 | https://docs.openvino.ai/2026/get-started/install-openvino.html |
| 工作流 | https://docs.openvino.ai/2026/openvino-workflow.html |
| GenAI 工作流 | https://docs.openvino.ai/2026/openvino-workflow-generative.html |

### 速查手册（PDF）

| 手册 | 说明 |
|------|------|
| OpenVINO Toolkit Cheat Sheet | 工具包速查表 |
| OpenVINO Quick Start Guide | 快速入门指南 |
| OpenVINO GenAI Quick-start Guide | GenAI 快速入门 |

### 社区与代码

| 资源 | 链接 |
|------|------|
| GitHub 仓库 | https://github.com/openvinotoolkit/openvino |
| NNCF 仓库 | https://github.com/openvinotoolkit/nncf |
| Hugging Face 模型 | https://huggingface.co/models?library=openvino |
| 成功案例 | https://docs.openvino.ai/2026/about-openvino.html |
| 性能基准 | https://docs.openvino.ai/2026/index.html |

### 关键 API 速查

```python
import openvino as ov

# 核心对象
core = ov.Core()                          # 入口
model = core.read_model("model.xml")      # 读取模型
compiled = core.compile_model(model, "AUTO")  # 编译
infer_req = compiled.create_infer_request()   # 推理请求

# 转换与保存
ov_model = ov.convert_model(pytorch_model, example_input=x)
ov.save_model(ov_model, "model.xml")

# 直接推理（简化写法）
result = ov.compile_model(ov_model)(input_data)
```

---

## 附录：概念关系图

```mermaid
graph TB
    subgraph 模型来源
        PT[PyTorch]
        TF[TensorFlow]
        ONNX[ONNX]
        PD[PaddlePaddle]
        IR[OpenVINO IR]
    end

    subgraph OpenVINO 工具链
        CONVERT[convert_model / ovc]
        NNCF[NNCF 优化]
        SAVE[save_model]
        COMPILE[compile_model]
        INFER[推理执行]
    end

    subgraph 部署方式
        LOCAL[本地 Runtime]
        SERVER[Model Server]
        TORCH[torch.compile]
    end

    subgraph 硬件
        CPU[CPU]
        GPU[GPU]
        NPU[NPU]
    end

    PT --> CONVERT
    TF --> CONVERT
    ONNX --> CONVERT
    PD --> CONVERT
    IR --> COMPILE

    CONVERT --> NNCF
    NNCF --> SAVE
    CONVERT --> COMPILE
    SAVE --> COMPILE
    COMPILE --> INFER

    INFER --> LOCAL
    INFER --> SERVER
    PT --> TORCH

    LOCAL --> CPU
    LOCAL --> GPU
    LOCAL --> NPU
    SERVER --> CPU
    SERVER --> GPU
```

---

*本文档根据 OpenVINO 2026.2 官方文档整理，如有更新请以 [官方文档](https://docs.openvino.ai/2026/documentation.html) 为准。*
