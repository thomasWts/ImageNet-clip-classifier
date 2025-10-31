# CLIP ImageNet 训练策略指南

本文档提供不同的参数冻结策略和训练技巧，帮助您根据数据量和计算资源选择最佳方案。

---

## 📊 训练策略对比

| 策略 | 冻结参数 | 训练速度 | 内存占用 | 适用场景 | 预期效果 |
|------|---------|---------|---------|---------|---------|
| **策略1: 仅训练分类头** | ✅ CLIP完全冻结 | ⚡⚡⚡ 最快 | 💾 最小 | 数据少(<1000样本/类) | 快速收敛，泛化好 |
| **策略2: 微调最后几层** | ⚠️ 部分冻结 | ⚡⚡ 中等 | 💾💾 中等 | 中等数据(1k-10k样本/类) | 平衡速度和性能 |
| **策略3: 全模型微调** | ❌ 全部可训练 | ⚡ 较慢 | 💾💾💾 较大 | 大数据(>10k样本/类) | 最佳性能 |
| **策略4: 渐进式解冻** | 🔄 逐步解冻 | ⚡⚡ 中等 | 💾💾 中等 | 任何场景 | 稳定训练 |

---

## 🎯 策略1: 仅训练分类头（推荐入门）

**适用场景**: 数据量小、计算资源有限、快速原型验证

### 使用方法

```python
# 在 main.ipynb 或命令行中设置
FREEZE_ENCODER = True
EPOCHS = 10
LR = 1e-3
BATCH_SIZE = 32

# 训练
best_ckpt = train(
    data_root=DATA_ROOT,
    output_dir='./checkpoints',
    device=device,
    freeze_encoder=True,  # 冻结CLIP编码器
    epochs=10,
    lr=1e-3,
    batch_size=32,
)
```

### 参数调优建议

```python
# 快速训练（适合调试）
EPOCHS = 5
LR = 5e-3
BATCH_SIZE = 64

# 标准训练（适合小数据集）
EPOCHS = 20
LR = 1e-3
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4

# 精细训练（追求最佳效果）
EPOCHS = 50
LR = 5e-4
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-5
```

**优点**: 
- ✅ 训练速度快（3-5分钟/epoch, 10类数据）
- ✅ 内存占用小（~4GB GPU）
- ✅ 不容易过拟合
- ✅ CLIP预训练特征质量高

**缺点**:
- ❌ 无法适应特定领域的视觉特征
- ❌ 性能上限受限于CLIP预训练质量

---

## 🚀 策略2: 微调最后几层

**适用场景**: 有一定数据量、希望提升性能、领域与ImageNet有差异

### 实现方法

创建新的训练脚本或修改 `CLIPClassifier`:

```python
class CLIPClassifierPartialFreeze(nn.Module):
    """部分冻结CLIP，只微调最后几层"""
    
    def __init__(self, num_classes, clip_arch="ViT-B/32", 
                 unfreeze_layers=3, device="cuda"):
        super().__init__()
        self.clip_model, _ = clip.load(clip_arch, device=device)
        
        # 先全部冻结
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # 解冻最后N层Transformer Block
        if hasattr(self.clip_model.visual, 'transformer'):
            total_layers = len(self.clip_model.visual.transformer.resblocks)
            for i in range(total_layers - unfreeze_layers, total_layers):
                for param in self.clip_model.visual.transformer.resblocks[i].parameters():
                    param.requires_grad = True
            print(f"✓ 解冻最后 {unfreeze_layers}/{total_layers} 层Transformer")
        
        # 分类头
        feat_dim = 512 if "ViT" in clip_arch else 1024
        self.classifier = nn.Linear(feat_dim, num_classes)
    
    def forward(self, images):
        feats = self.clip_model.encode_image(images).float()
        return self.classifier(feats)
```

### 训练参数建议

```python
# 使用差分学习率
model = CLIPClassifierPartialFreeze(
    num_classes=NUM_CLASSES, 
    unfreeze_layers=3  # 只解冻最后3层
)

# 为不同层设置不同学习率
optimizer = optim.AdamW([
    {'params': model.classifier.parameters(), 'lr': 1e-3},  # 分类头高学习率
    {'params': [p for n, p in model.clip_model.named_parameters() 
                if p.requires_grad], 'lr': 1e-5}  # CLIP层低学习率
], weight_decay=1e-4)

# 训练配置
EPOCHS = 30
BATCH_SIZE = 24
```

**优点**:
- ✅ 性能比完全冻结高5-10%
- ✅ 可适应特定领域
- ✅ 相对稳定不易过拟合

**缺点**:
- ⚠️ 需要更多数据（建议每类>500样本）
- ⚠️ 训练时间增加2-3倍
- ⚠️ 内存占用增加（~8GB GPU）

---

## 🔥 策略3: 全模型微调

**适用场景**: 大数据集、充足GPU资源、追求最高性能

### 使用方法

```python
# 在训练时设置
best_ckpt = train(
    data_root=DATA_ROOT,
    freeze_encoder=False,  # ❌ 不冻结
    epochs=50,
    lr=1e-5,  # 📉 降低学习率
    batch_size=16,  # 📉 减小batch size（避免OOM）
    weight_decay=1e-4,
    use_amp=True,  # ✅ 必须使用混合精度
)
```

### 关键参数

```python
# 全微调推荐配置
EPOCHS = 50-100
LR = 1e-5 to 5e-6  # ⚠️ 必须用小学习率
BATCH_SIZE = 8-16  # 受GPU内存限制
WEIGHT_DECAY = 1e-4 to 1e-3
USE_AMP = True  # 必须开启
```

**优点**:
- ✅ 最高性能（可提升10-20%准确率）
- ✅ 完全适应目标任务

**缺点**:
- ❌ 训练缓慢（10-20分钟/epoch）
- ❌ 容易过拟合（需要数据增强）
- ❌ 内存占用大（~12-16GB GPU）
- ❌ 需要大量数据

---

## 🔄 策略4: 渐进式解冻（最稳定）

**适用场景**: 任何场景，特别适合中等数据量

### 实现步骤

```python
# 阶段1: 只训练分类头（5 epochs）
model = CLIPClassifier(num_classes=10, freeze_encoder=True)
train_epochs(model, train_loader, epochs=5, lr=1e-3)

# 阶段2: 解冻最后3层（10 epochs）
for i in range(-3, 0):
    for param in model.clip_model.visual.transformer.resblocks[i].parameters():
        param.requires_grad = True
train_epochs(model, train_loader, epochs=10, lr=1e-4)

# 阶段3: 解冻全部（15 epochs）
for param in model.clip_model.parameters():
    param.requires_grad = True
train_epochs(model, train_loader, epochs=15, lr=1e-5)
```

**优点**:
- ✅ 训练稳定，不易崩溃
- ✅ 适应性强
- ✅ 可控制训练成本

---

## 🛠️ 快速切换脚本

我为您创建了一个便捷的训练配置切换脚本：

```python
# train_configs.py
CONFIGS = {
    'fast': {
        'freeze_encoder': True,
        'epochs': 5,
        'lr': 5e-3,
        'batch_size': 64,
        'description': '快速调试，5分钟完成'
    },
    'baseline': {
        'freeze_encoder': True,
        'epochs': 20,
        'lr': 1e-3,
        'batch_size': 32,
        'description': '标准基线，适合小数据集'
    },
    'finetune': {
        'freeze_encoder': False,
        'epochs': 50,
        'lr': 1e-5,
        'batch_size': 16,
        'description': '全模型微调，需要大数据集'
    },
    'partial': {
        'freeze_encoder': False,  # 需配合自定义模型
        'epochs': 30,
        'lr': 1e-4,
        'batch_size': 24,
        'description': '部分微调，平衡性能与速度'
    }
}

# 使用方式
config = CONFIGS['baseline']
train(**config)
```

---

## 📈 性能优化技巧

### 1. 学习率调优

```python
# 学习率查找器（找到最佳LR）
from torch_lr_finder import LRFinder

lr_finder = LRFinder(model, optimizer, criterion, device="cuda")
lr_finder.range_test(train_loader, end_lr=1, num_iter=100)
lr_finder.plot()  # 查看曲线，选择loss下降最快的LR
```

### 2. 数据增强策略

```python
# 针对冻结模型：轻度增强
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CLIP_MEAN, CLIP_STD)
])

# 针对微调模型：强数据增强
from torchvision.transforms import autoaugment
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    autoaugment.AutoAugment(),  # 自动增强
    transforms.ToTensor(),
    transforms.Normalize(CLIP_MEAN, CLIP_STD)
])
```

### 3. 正则化技巧

```python
# Dropout调整
self.classifier = nn.Sequential(
    nn.Dropout(0.3),  # 全微调时增加到0.3-0.5
    nn.Linear(feat_dim, num_classes)
)

# Label Smoothing
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# Mixup数据增强
def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0))
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam
```

---

## 🎓 实验建议

### 对于10类、每类1300张图的数据集：

**推荐方案**:
1. **先跑基线**（策略1）: 
   - `freeze_encoder=True, epochs=20, lr=1e-3`
   - 预期准确率: 85-92%
   
2. **如果性能不满意，尝试策略2**（部分微调）:
   - 解冻最后3层
   - `epochs=30, lr=1e-4`
   - 预期提升: +3-7%

3. **如果有时间，测试策略4**（渐进式）:
   - 最稳定的提升方案
   - 预期提升: +5-10%

### 时间预算参考（10类，GTX 3090）:
- 策略1: ~30分钟（20 epochs）
- 策略2: ~2小时（30 epochs）
- 策略3: ~4小时（50 epochs）
- 策略4: ~3小时（分阶段）

---

## 🔍 监控指标

训练时注意观察：

```python
# 健康的训练曲线特征
✅ Train Loss 稳定下降
✅ Val Loss 跟随Train Loss下降（gap < 0.3）
✅ Val Acc 持续上升
✅ 学习率衰减平滑

# 问题信号
⚠️ Val Loss 上升 → 过拟合，减少epochs或增加正则化
⚠️ Train/Val gap太大 → 增加数据增强或dropout
⚠️ Loss震荡 → 降低学习率
⚠️ Loss不下降 → 提高学习率或检查数据
```

---

## 📝 总结

| 您的需求 | 推荐策略 | 关键参数 |
|---------|---------|---------|
| 快速验证想法 | 策略1 | `freeze=True, epochs=5, lr=5e-3` |
| 正常训练 | 策略1 | `freeze=True, epochs=20, lr=1e-3` |
| 提升性能 | 策略2 | `unfreeze_last_N=3, epochs=30, lr=1e-4` |
| 追求极致 | 策略3 | `freeze=False, epochs=50, lr=1e-5` |
| 稳定可靠 | 策略4 | 渐进式解冻 |

**下一步**: 
1. 在 `main.ipynb` 中修改 `FREEZE_ENCODER` 和相关参数
2. 运行训练单元格
3. 观察验证集准确率和训练时间
4. 根据结果调整策略
