# SRPlayNet

该项目是一个实验性作品，基于屏幕捕捉和深度学习模型，进行GAL游戏《交响乐之雨》(Symphonic Rain)中乐曲的自动化演奏。实现过程中，通过与DeepSeek对话得到了很多帮助，在此表示感谢。

## 模型限制

- 当前模型只训练了Normal模式的8个音符的识别。
- 只适配固定区域的识别，需要以窗口模式启动Symphonic Rain，从全屏切换到窗口模式是不行的，窗口内容会略有差别导致坐标偏差
- 程序仅在启动时会自动寻找名为“交响乐之雨”的窗口，并将窗口移动到特定位置，截屏区域起点为(360, 487)，实际的模型输入大小为128x224
- 程序启动后会模拟键入A是正常现象，模拟一次输入使得keyboard库初始化，避免正式演奏时首次键入延时过大

## 运行效果

![演奏分数](./pic/doc/ss0.jpg?raw=true)
![秘密](./pic/doc/ss1.jpg?raw=true)
![模型加载](./pic/doc/ss2.png?raw=true)

## 入口

`04_play.py`（主运行脚本）

### 主要功能概述

- 04_play.py：程序入口。负责：解析命令行参数、查找目标窗口、创建 `Player` 与 `ScreenRecorder` 实例，按回车键开始/停止采集与播放。默认模型路径为 `./save/20260210_234747/best_model_epoch115_x0.0000_f10.9974.pth`，第二个参数若以 `T` 开头则保存截图与播放记录。
- ScreenRecorder：基于 `mss` 的高性能屏幕捕获器，支持将每帧传入回调（`on_grab`），并使用线程池异步保存帧到磁盘。
- Player：将屏幕帧传入 `PlayInferenceV3` 进行推理，使用 `KeyTracker` / `KeyInst` 跟踪谱面对象并根据位置与速度决定按键时序，最终通过 `KeyboardEventSimulator`（由 `kbsim.py` 提供）发送按键事件。
- play_inference_v3.py：模型加载与推理封装类 `PlayInferenceV3`，包含图像预处理（resize/crop/normalize）、模型加载、单张/批量推理与解码调用。
- play_net_v3.py：模型定义 `PlayNetV3`，包含轻量化骨干、注意力机制、输出头以及基于先验的解码（`decode_with_prior`）。
- constant.py：常量定义（输入尺寸、模型裁切参数、按键集合 `KEYSET_CURR` 等）。
- kbsim.py：按键模拟抽象。当前实现基于 `keyboard` 库（可替换为其他实现，例如 Arduino 串口）。

### 运行依赖
- Python 3.8+
- torch (与 CUDA 可选)
- torchvision (可选)
- opencv-python
- mss (用于屏幕捕捉)
- pyautogui (用于移动窗口到指定位置)
- keyboard (用于模拟按键输入)
- numpy
- pillow
- torchsummary

### 快速使用示例
- 以窗口模式启动 Symphony Rain
- 在项目根下运行以下命令，运行后Symphony Rain窗口会自动移动到指定位置
```bash
python ./04_play.py ./save/20260210_234747/best_model_epoch115_x0.0000_f10.9974.pth F
```
- 在命令行窗口中按回车键启动演奏
- 在Symphony Rain中进入Free Play模式，并选择曲目开始
- 保持Symphony Rain窗口聚焦，脚本会自动开始捕获屏幕并推理，并模拟演奏输入

### 参数说明

- 第一个参数（可选）：模型路径，缺省为 `./save/20260210_234747/best_model_epoch115_x0.0000_f10.9974.pth`。
- 第二个参数（可选）：若以 `T` 开头则保存截图与输出记录，否则仅实时播放不保存。

### 重要提示

- 先打开Symphony Rain窗口，再运行脚本才能自动将游戏窗口移动到指定位置
- 运行脚本后，需要在命令行窗口内按下Enter键才开始捕捉屏幕并推理
- 演奏期间需要保持Symphony Rain窗口聚焦

## 实现方式

屏幕捕捉演奏判定区域，送入预训练的深度学习模型推理得到每个音符所在的位置，通过按键模拟演奏即将进入演奏区的音符。

屏幕捕捉通过mss库实现，可以将截图保存到磁盘，用于后续分析，但是保存可能会影响到性能，演奏时建议关闭。

模型输入为128x224的图片，通过一个简化的骨干网络输出的特征图分辨率为128x1，特征图保留了X方向的原始分辨率以便精确定位，输出头定位了特征图上每个点包含的所有可能音符的概率。通过解码模型的输出，可以得到图片上每个音符中心点精确的X坐标，由于Y坐标对于演奏没有作用，所以模型不输出Y坐标。

演奏使用keyboard库模拟键盘输入实现，跟踪模型输出的每个音符，当其坐标到达判定区域，模拟按下该键。由于截图和模型推理的延时，目前的实现中需要略提前一些按键。

## 文件列表

- [04_play.py](04_play.py)：程序入口，包含 `ScreenRecorder`、`Player`、`KeyTracker` 实现与 `main()`。
- [constant.py](constant.py)：尺寸与按键集合定义（`KEYSET_CURR` 默认为 `KEYSET_EASY`）。
- [kbsim.py](kbsim.py)：按键模拟接口与实现（当前使用 `keyboard`）。
- [play_inference_v3.py](play_inference_v3.py)：模型加载/预处理/推理封装类 `PlayInferenceV3`。
- [play_net_v3.py](play_net_v3.py)：神经网络结构 `PlayNetV3` 与解码逻辑。
- save/：默认模型与训练检查点存放位置。
