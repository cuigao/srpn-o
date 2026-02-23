import torch
import torch.nn as nn

class PlayNetV3(nn.Module):
    def __init__(self, num_classes=30, min_object_distance=24, max_pos_active=2):
        super().__init__()
        self.num_classes = num_classes
        self.min_distance = min_object_distance
        self.max_pos_active = max_pos_active

        # 轻量化主干网络
        self.backbone = nn.Sequential(
            # 第一阶段 - 快速下采样 [B, 32, 112, 128]
            nn.Conv2d(3, 32, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            
            # MobileNet风格的深度可分离卷积
            self._make_ds_block(32, 64, 3, 1),  # [B, 64, 112, 128]
            self._make_ds_block(64, 128, 3, (2,1)),  # [B, 128, 56, 128]
            self._make_ds_block(128, 128, 3, 1),  # [B, 128, 56, 128]
            self._make_ds_block(128, 256, 3, (2,1)),  # [B, 256, 28, 128]
            self._make_ds_block(256, 256, 3, 1), # [B, 256, 28, 128]

            # 池化降低高度：32x28 -> 32x14
            nn.AdaptiveAvgPool2d((7, None)),
        )

        # backbone输出通道数
        BB_OCH = 256

        # 注意力机制：帮助网络关注重要区域
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(BB_OCH, BB_OCH//4, 1),
            nn.ReLU6(inplace=True),
            nn.Conv2d(BB_OCH//4, 1, 1),
            nn.Sigmoid(),  # 生成注意力图
        )
        self.channel_attention = nn.Sequential(
            nn.Conv2d(BB_OCH, BB_OCH//4, kernel_size=1),
            nn.ReLU6(inplace=True),
            nn.Conv2d(BB_OCH//4, BB_OCH, kernel_size=1),
            nn.Sigmoid()
        )

        # 3. 多标签分类头
        # 输出: [B, 1+num_classes, 1, 128]
        # 通道0: 置信度（是否有物体）
        # 通道1-30: 每个类别的存在概率（独立sigmoid）
        self.head = nn.Sequential(
            nn.AdaptiveMaxPool2d((1, None)),

            nn.Conv2d(BB_OCH, 64, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),

            nn.Conv2d(64, 1 + num_classes, kernel_size=1)  # +1 for confidence
        )

    def _make_ds_block(self, in_c, out_c, kernel, stride):
        """深度可分离卷积块"""
        return nn.Sequential(
            # 深度卷积
            nn.Conv2d(in_c, in_c, kernel_size=kernel, stride=stride, padding=1, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.ReLU6(inplace=True),
            
            # 点卷积
            nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True)
        )
    
    def forward(self, x):
        # 输入: [B, 3, 224, 128]
        features = self.backbone(x)  # [B, 256, 7, 128]

        # 应用注意力
        spatial_attn = self.spatial_attention(features)
        channel_attn = self.channel_attention(features)
        attended_features = features * spatial_attn * channel_attn

        # 预测
        predictions = self.head(attended_features).squeeze(2)

        # 分离输出，直接输出logits
        confidence = predictions[:, 0, :]  # [B, W]
        class_probs = predictions[:, 1:, :]  # [B, C, W]
        
        return confidence, class_probs

    def decode_with_prior(self, confidence, class_probs, 
                         conf_thresh=0.5, cls_thresh=0.3):
        """
        解码，利用场景先验
        先验1：同一位置可有多类别
        先验2：不同位置至少间隔min_distance像素
        """
        batch_size, num_classes, width = class_probs.shape
        
        all_detections = []
        
        for b in range(batch_size):
            conf = torch.sigmoid(confidence[b])  # [W]
            probs = torch.sigmoid(class_probs[b])  # [C, W]
            
            # 找到置信度高的位置
            high_conf_indices = torch.where(conf > conf_thresh)[0]
            
            detections = []
            
            # 对每个高置信度位置
            for idx in high_conf_indices:
                x_pos = idx.item()  # 特征图位置
                
                # 检查所有类别
                for cls in range(num_classes):
                    if probs[cls, idx] > cls_thresh:
                        detections.append({
                            'x': float(x_pos),  # 整数位置，如果需要亚像素可扩展
                            'class': cls,
                            'confidence': conf[idx].item(),
                            'prob': probs[cls, idx].item(),
                            'score': conf[idx].item() * probs[cls, idx].item()
                        })
            
            # 后处理：利用先验
            # 同一x位置的不同类别都保留（先验1）
            # 不同x位置按置信度排序，太近的抑制（先验2）
            processed = self._nms_with_prior(detections)
            all_detections.append(processed)
        
        return all_detections
    
    def _nms_with_prior(self, detections):
        """非极大值抑制，利用先验"""
        if not detections:
            return []
        
        # 按combined_score排序
        detections.sort(key=lambda x: x['score'], reverse=True)
        
        keep = []
        used_positions = []
        
        for det in detections:
            x = det['x']
            cls = det['class']
            
            # 检查是否与已有检测太近
            too_close = False
            pos_active_count = 0
            for (used_x, used_cls) in used_positions:
                # 半宽阈值内出现了相同的类别
                if abs(x - used_x) < self.min_distance / 2:
                    pos_active_count += 1
                    if pos_active_count >= self.max_pos_active:
                        too_close = True
                        break
                    if used_cls == cls:
                        too_close = True
                        break
            
            if not too_close:
                keep.append(det)
                used_positions.append((x, cls))
        
        # 按x位置排序
        keep.sort(key=lambda x: x['x'])
        return keep
