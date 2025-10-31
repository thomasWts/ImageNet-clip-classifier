"""
CLIP分类器的不同冻结策略实现
提供多种训练配置供快速切换
"""

import torch
import torch.nn as nn
import clip


# ==================== 策略1: 完全冻结（基线） ====================
class CLIPClassifierFrozen(nn.Module):
    """完全冻结CLIP编码器，只训练分类头"""
    
    def __init__(self, num_classes, clip_arch="ViT-B/32", device="cuda"):
        super().__init__()
        self.clip_model, _ = clip.load(clip_arch, device=device)
        
        # 冻结所有CLIP参数
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # 分类头
        feat_dim = 512 if "ViT" in clip_arch else 1024
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(feat_dim, num_classes)
        )
        self.classifier.to(device)
        print(f"✓ 策略1: 完全冻结CLIP，只训练分类头 ({feat_dim}→{num_classes})")
    
    def forward(self, images):
        with torch.no_grad():
            feats = self.clip_model.encode_image(images)
        feats = feats.float()
        return self.classifier(feats)


# ==================== 策略2: 部分微调 ====================
class CLIPClassifierPartial(nn.Module):
    """解冻CLIP的最后N层Transformer Block"""
    
    def __init__(self, num_classes, clip_arch="ViT-B/32", 
                 unfreeze_layers=3, device="cuda"):
        super().__init__()
        self.clip_model, _ = clip.load(clip_arch, device=device)
        
        # 先全部冻结
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # 解冻最后N层
        if hasattr(self.clip_model.visual, 'transformer'):
            blocks = self.clip_model.visual.transformer.resblocks
            total_layers = len(blocks)
            
            for i in range(total_layers - unfreeze_layers, total_layers):
                for param in blocks[i].parameters():
                    param.requires_grad = True
            
            print(f"✓ 策略2: 解冻最后 {unfreeze_layers}/{total_layers} 层Transformer")
        else:
            print("⚠️ 当前架构不支持部分解冻（非ViT）")
        
        # 分类头
        feat_dim = 512 if "ViT" in clip_arch else 1024
        self.classifier = nn.Linear(feat_dim, num_classes)
        self.classifier.to(device)
    
    def forward(self, images):
        feats = self.clip_model.encode_image(images).float()
        return self.classifier(feats)


# ==================== 策略3: 全模型微调 ====================
class CLIPClassifierFull(nn.Module):
    """完全解冻，全模型微调"""
    
    def __init__(self, num_classes, clip_arch="ViT-B/32", device="cuda"):
        super().__init__()
        self.clip_model, _ = clip.load(clip_arch, device=device)
        
        # 全部解冻
        for param in self.clip_model.parameters():
            param.requires_grad = True
        
        # 分类头
        feat_dim = 512 if "ViT" in clip_arch else 1024
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),  # 更高的dropout防止过拟合
            nn.Linear(feat_dim, num_classes)
        )
        self.classifier.to(device)
        
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"✓ 策略3: 全模型微调，可训练参数: {trainable:,}")
    
    def forward(self, images):
        feats = self.clip_model.encode_image(images).float()
        return self.classifier(feats)


# ==================== 预定义训练配置 ====================
TRAINING_CONFIGS = {
    # 快速调试
    'debug': {
        'model_class': CLIPClassifierFrozen,
        'epochs': 2,
        'lr': 1e-3,
        'batch_size': 64,
        'weight_decay': 1e-4,
        'use_amp': True,
        'use_aug': False,
        'description': '快速调试，2 epoch验证流程'
    },
    
    # 标准基线（冻结）
    'baseline': {
        'model_class': CLIPClassifierFrozen,
        'epochs': 20,
        'lr': 1e-3,
        'batch_size': 32,
        'weight_decay': 1e-4,
        'use_amp': True,
        'use_aug': True,
        'description': '标准基线，适合小数据集（<10k样本）'
    },
    
    # 部分微调
    'partial_3layers': {
        'model_class': CLIPClassifierPartial,
        'model_kwargs': {'unfreeze_layers': 3},
        'epochs': 30,
        'lr': 1e-4,  # 降低学习率
        'batch_size': 24,
        'weight_decay': 1e-4,
        'use_amp': True,
        'use_aug': True,
        'description': '解冻最后3层，适合中等数据集（10k-50k样本）'
    },
    
    'partial_6layers': {
        'model_class': CLIPClassifierPartial,
        'model_kwargs': {'unfreeze_layers': 6},
        'epochs': 40,
        'lr': 5e-5,
        'batch_size': 20,
        'weight_decay': 1e-4,
        'use_amp': True,
        'use_aug': True,
        'description': '解冻最后6层，适合大数据集（>50k样本）'
    },
    
    # 全模型微调
    'full_finetune': {
        'model_class': CLIPClassifierFull,
        'epochs': 50,
        'lr': 1e-5,  # 必须用小学习率
        'batch_size': 16,
        'weight_decay': 5e-4,
        'use_amp': True,
        'use_aug': True,
        'description': '全模型微调，需要大数据集和强GPU（>100k样本）'
    },
    
    # 精细训练（追求最佳效果）
    'best_quality': {
        'model_class': CLIPClassifierFrozen,
        'epochs': 50,
        'lr': 5e-4,
        'batch_size': 16,
        'weight_decay': 1e-5,
        'use_amp': True,
        'use_aug': True,
        'description': '精细训练，更多epoch和更小batch size'
    }
}


# ==================== 差分学习率优化器 ====================
def create_optimizer_with_diff_lr(model, base_lr=1e-3, head_lr_mult=10, weight_decay=1e-4):
    """
    为CLIP层和分类头设置不同的学习率
    
    Args:
        model: CLIPClassifier模型
        base_lr: CLIP层的基础学习率
        head_lr_mult: 分类头学习率倍数
        weight_decay: 权重衰减
    
    Returns:
        optimizer
    """
    # 分离参数组
    clip_params = []
    head_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'classifier' in name:
            head_params.append(param)
        else:
            clip_params.append(param)
    
    # 构建参数组
    param_groups = []
    if clip_params:
        param_groups.append({
            'params': clip_params, 
            'lr': base_lr,
            'name': 'clip_encoder'
        })
    if head_params:
        param_groups.append({
            'params': head_params, 
            'lr': base_lr * head_lr_mult,
            'name': 'classifier_head'
        })
    
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    print(f"✓ 差分学习率: CLIP={base_lr:.0e}, 分类头={base_lr*head_lr_mult:.0e}")
    
    return optimizer


# ==================== 使用示例 ====================
def get_model_and_config(config_name='baseline', num_classes=10, device='cuda'):
    """
    根据配置名称获取模型和训练配置
    
    Args:
        config_name: 配置名称（'debug', 'baseline', 'partial_3layers'等）
        num_classes: 分类数量
        device: 设备
    
    Returns:
        model, config_dict
    """
    if config_name not in TRAINING_CONFIGS:
        available = list(TRAINING_CONFIGS.keys())
        raise ValueError(f"未知配置: {config_name}. 可用配置: {available}")
    
    config = TRAINING_CONFIGS[config_name].copy()
    
    # 创建模型
    model_class = config.pop('model_class')
    model_kwargs = config.pop('model_kwargs', {})
    description = config.pop('description')
    
    print(f"\n{'='*60}")
    print(f"配置: {config_name}")
    print(f"说明: {description}")
    print(f"{'='*60}\n")
    
    model = model_class(num_classes=num_classes, device=device, **model_kwargs)
    
    return model, config


if __name__ == "__main__":
    # 演示所有配置
    print("\n" + "="*70)
    print("可用的训练配置：")
    print("="*70)
    
    for name, cfg in TRAINING_CONFIGS.items():
        print(f"\n【{name}】")
        print(f"  描述: {cfg['description']}")
        print(f"  模型: {cfg['model_class'].__name__}")
        print(f"  Epochs: {cfg['epochs']}")
        print(f"  学习率: {cfg['lr']:.0e}")
        print(f"  Batch Size: {cfg['batch_size']}")
        print(f"  数据增强: {'是' if cfg['use_aug'] else '否'}")
    
    print("\n" + "="*70)
    print("使用示例:")
    print("="*70)
    print("""
# 方式1: 直接使用预定义配置
from clip_strategies import get_model_and_config

model, config = get_model_and_config('baseline', num_classes=10)
# 然后使用config中的参数训练

# 方式2: 自定义模型
from clip_strategies import CLIPClassifierPartial

model = CLIPClassifierPartial(num_classes=10, unfreeze_layers=3)

# 方式3: 使用差分学习率
from clip_strategies import create_optimizer_with_diff_lr

optimizer = create_optimizer_with_diff_lr(
    model, 
    base_lr=1e-4,      # CLIP层学习率
    head_lr_mult=10    # 分类头学习率 = 1e-4 * 10 = 1e-3
)
    """)
