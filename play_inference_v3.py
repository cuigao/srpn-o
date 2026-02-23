import torch
from torchsummary import summary
import numpy as np
import cv2
import os

from play_net_v3 import PlayNetV3
import constant

# ==================== 2. 模型加载器 ====================
class PlayInferenceV3:
    def __init__(self, model_path, keyset, device='cuda'):
        """
        初始化分类器
        
        参数:
            model_path: 训练好的.pth模型文件路径
            device: 'cuda' 或 'cpu'
        """
        self.device = torch.device(device)
        self.keyset = keyset
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # 与训练时相同的图像预处理参数
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])
        
        print(f"✅ 模型加载成功，设备: {self.device}")
        print(f"   模型路径: {model_path}")
        
    def _load_model(self, model_path):
        """加载模型权重"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型文件: {model_path}")
        
        # 创建模型实例
        model = PlayNetV3(len(self.keyset))
        
        # 加载检查点
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # 处理不同的保存格式
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ 加载模型权重 (epoch {checkpoint.get('epoch', '?')})")
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
            print("✅ 加载模型权重 (state_dict格式)")
        else:
            # 直接是模型权重
            model.load_state_dict(checkpoint)
            print("✅ 加载模型权重 (直接权重格式)")
        
        # 移动到指定设备
        model = model.to(self.device)

        summary(model, input_size=(3, constant.MI_H, constant.MI_W))

        return model
    
    # ==================== 3. 图像预处理 ====================
    def preprocess_image(self, image):
        """
        预处理图像，支持多种输入格式
        
        参数:
            image: 可以是以下格式:
                  - OpenCV BGR图像 (numpy数组)
                  - PIL Image对象
                  - 图像文件路径 (str)
        
        返回:
            preprocessed_tensor: 预处理后的PyTorch张量 [1, 3, 224, 224]
        """
        # 处理不同输入格式
        if isinstance(image, str):
            # 如果是文件路径，用OpenCV读取
            if not os.path.exists(image):
                raise FileNotFoundError(f"找不到图像文件: {image}")
            image_cv = cv2.imread(image)
            if image_cv is None:
                raise ValueError(f"无法读取图像: {image}")
        elif isinstance(image, np.ndarray):
            # 已经是OpenCV图像
            image_cv = image.copy()
        elif 'PIL' in str(type(image)):
            # PIL图像转换为OpenCV格式
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            raise TypeError("不支持的图像格式，请提供OpenCV图像、PIL图像或文件路径")
        
        # 保存原始图像用于可视化
        self.original_image = image_cv
        
        # OpenCV图像预处理流程
        # 1. 转换颜色空间 BGR -> RGB
        image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        
        # 2. 调整大小到224x224
        h, w = image_rgb.shape[:2]
        if h != constant.RI_H or w != constant.RI_W:
            image_resized = cv2.resize(image_rgb, (constant.RI_H, constant.RI_W), interpolation=cv2.INTER_AREA)
        else:
            image_resized = image_rgb
        
        # 2.5 裁切到MI_H, MI_W
        if constant.MI_W != constant.RI_W or constant.MI_H != constant.RI_H:
            image_cropped = image_resized[constant.MI_Y:(constant.MI_Y+constant.MI_H), constant.MI_X:(constant.MI_X+constant.MI_W)]
        else:
            image_cropped = image_resized
        
        # 3. 转换为float32并归一化 [0, 1]
        image_float = image_cropped.astype(np.float32) / 255.0
        
        # 4. 应用与训练相同的标准化
        image_normalized = (image_float - self.mean) / self.std
        
        # 5. 调整维度顺序: HWC -> CHW
        image_chw = np.transpose(image_normalized, (2, 0, 1))
        
        # 6. 添加批次维度并转换为张量
        image_batched = np.expand_dims(image_chw, axis=0)
        tensor = torch.from_numpy(image_batched).float()
        
        return tensor.to(self.device)
    
    def preprocess_batch(self, image_list):
        """批量预处理图像"""
        tensors = []
        for img in image_list:
            tensor = self.preprocess_image(img)
            tensors.append(tensor)
        
        # 拼接成一个批次
        batch_tensor = torch.cat(tensors, dim=0)
        return batch_tensor
    
    # ==================== 4. 推理函数 ====================
    def predict_single(self, image):
        """
        对单张图像进行推理
        
        返回:
            result_dict: 包含预测结果的字典
        """
        # 预处理
        input_tensor = self.preprocess_image(image)
        
        # 推理
        with torch.no_grad():
            conf_logits, cls_logits = self.model(input_tensor)
            detections = self.model.decode_with_prior(conf_logits, cls_logits)
        
        # 解析结果
        return detections[0]
    
    def predict_batch(self, image_list):
        """批量推理"""
        # 预处理
        input_tensor = self.preprocess_batch(image_list)
        
        # 推理
        with torch.no_grad():
            conf_logits, cls_logits = self.model(input_tensor)
            detections = self.model.decode_with_prior(conf_logits, cls_logits)

        # 解析每个样本
        return detections
    