# 🔊 ECAPA-TDNN 说话人识别系统

基于 **ECAPA-TDNN** 架构的先进说话人识别系统，专为高精度实时说话人验证设计。

---

## ✨ 功能特性

- **🎯 高精度识别**: 采用ECAPA-TDNN架构，实现卓越的说话人嵌入提取
- **⚡ 实时处理**: 基于流的音频处理，支持实时说话人验证
- **🔄 多格式支持**: 支持WAV文件、原始字节和numpy数组输入
- **📦 预训练模型**: 包含即用型预训练模型
- **🎙️ 说话人注册**: 简单易用的说话人注册和管理功能
- **🔍 实时匹配**: 从音频流中实时识别说话人

---

## 🚀 快速开始

### 环境要求

```bash
# 安装必要依赖
pip install numpy torch torchaudio soundfile pyaudio
```

### 安装项目

```bash
git clone <repository-url>
cd ECAPA-TDNN
pip install -r requirements.txt
```

---

## 📁 项目结构

```
ECAPA-TDNN/
├── 📁 data/              # 说话人注册音频文件目录
│   ├── DX.wav            # 示例注册说话人
│   └── QYJ.wav           # 示例注册说话人
├── 📁 exps/              # 模型和TDNN实现
│   ├── model.pth         # 预训练模型权重
│   ├── model.py          # 说话人识别模型封装
│   └── tdnn.py           # ECAPA-TDNN实现
├── 📜 注册.py            # 说话人注册脚本
├── 📜 流.py              # 实时流处理脚本
└── 📜 README.md          # 英文文档
```

---

## 🎙️ 使用方法

### 1. 说话人注册

通过录制语音来注册新说话人：

```python
from 注册 import AudioTest

# 创建音频录制器
at = AudioTest()

# 录制并保存说话人语音（8秒）
at.record(out_file='张三.wav', rec_time=8)

# 播放录制的语音
at.play('张三.wav')
```

### 2. 提取说话人嵌入

```python
from exps.model import SPModel

# 初始化模型
model = SPModel()

# 从音频文件提取嵌入
embedding = model.encoder('data/张三.wav')

# 从numpy数组或字节数据提取嵌入
# embedding = model.encoder(audio_np_array)
# embedding = model.encoder(audio_bytes)
```

### 3. 实时说话人验证

运行实时说话人验证：

```bash
python 流.py
```

系统将：
1. 从 `data/` 目录加载所有已注册的说话人
2. 开始从麦克风捕获音频
3. 持续将输入音频与已注册说话人进行匹配
4. 输出识别结果或"Unknown"（未知说话人）

---

## 🧠 模型架构

### ECAPA-TDNN 概述

ECAPA-TDNN（强调通道注意力、传播和聚合的TDNN）架构包含以下组件：

| 组件 | 描述 |
|------|------|
| **PreEmphasis** | 音频预处理高通滤波器 |
| **MelSpectrogram** | 将波形转换为梅尔频率频谱图 |
| **Bottle2neck** | 带有通道注意力的Res2Net模块 |
| **SE Module** | Squeeze-and-Excitation通道注意力模块 |
| **Attention Pooling** | 可学习的帧级特征聚合 |
| **Statistics Pooling** | 均值和标准差池化 |

### 模型流程

```
音频波形 → 预加重滤波 → 梅尔频谱图 → 频谱增强
    → 一维卷积 → Bottle2neck×3 → 多尺度聚合
    → 注意力池化 → 统计池化 → 说话人嵌入
```

---

## 🔧 配置参数

### 流处理参数

| 参数 | 默认值 | 描述 |
|------|--------|------|
| `sec` | 1 | 每个音频块的时长（秒） |
| `thresd` | 0.3 | 匹配阈值（0-1） |
| `maxsize` | 10 | 音频队列最大容量 |

### 模型参数

| 参数 | 默认值 | 描述 |
|------|--------|------|
| `C` | 1024 | TDNN模块的通道数 |
| `max_audio` | 48240 | 最大音频长度（300帧） |
| `embedding_dim` | 192 | 输出嵌入维度 |

---

## 📊 性能指标

- **嵌入维度**: 192维说话人嵌入
- **模型大小**: 紧凑的预训练模型（约100MB）
- **推理时间**: 每音频块 <100ms
- **准确率**: 在说话人验证基准测试中达到最先进水平

---

## 🔍 API 参考

### SPModel 类

```python
class SPModel(nn.Module):
    """基于ECAPA-TDNN的说话人识别模型"""
    
    def encoder(file):
        """
        从音频中提取说话人嵌入。
        
        参数:
            file (str/np.ndarray/bytes): 输入音频
            
        返回:
            list: [完整音频嵌入, 分段音频嵌入]
        """
```

### 辅助函数

```python
def get_score(test_embedding, enroll_embedding):
    """
    计算两个嵌入之间的相似度分数。
    
    返回:
        float: 相似度分数（0-1）
    """
```

---

## 📝 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

---

## 🤝 贡献

欢迎贡献代码！请随时提交问题和拉取请求。

---

## 📧 联系方式

如有问题或需要支持，请联系开发团队。

---

⭐ **如果您觉得这个项目有用，请给它一个星标！**
