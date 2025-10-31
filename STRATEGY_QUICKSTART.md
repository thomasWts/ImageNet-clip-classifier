# 🎯 CLIP分类器训练策略快速指南

## 📁 新增文件

| 文件 | 用途 | 使用场景 |
|------|------|---------|
| `TRAINING_STRATEGIES.md` | 📖 详细策略说明文档 | 了解各种训练策略的原理和选择 |
| `clip_strategies.py` | 🔧 策略实现代码 | 快速切换不同的训练配置 |
| `strategy_comparison.ipynb` | 📊 交互式对比实验 | Jupyter中对比不同策略效果 |
| `quick_train.py` | ⚡ 命令行快速训练 | 一行命令启动训练 |

---

## 🚀 快速开始

### 方法1: 命令行（推荐）

```bash
# 快速调试（2 epochs验证代码）
python quick_train.py --strategy debug --num_classes 10

# 标准训练（冻结CLIP，20 epochs）
python quick_train.py --strategy baseline --num_classes 10

# 部分微调（解冻3层，30 epochs）
python quick_train.py --strategy partial_3layers --num_classes 10

# 自定义参数
python quick_train.py --strategy baseline --epochs 50 --lr 5e-4 --batch_size 16
```

### 方法2: 在Notebook中

```python
# 在 main.ipynb 中修改这些变量
NUM_CLASSES = 10
FREEZE_ENCODER = True  # True=冻结, False=微调
EPOCHS = 20
LR = 1e-3
BATCH_SIZE = 32

# 运行训练单元格
```

### 方法3: 使用策略模块

```python
from clip_strategies import get_model_and_config

# 获取预定义配置
model, config = get_model_and_config('baseline', num_classes=10)

# 使用config中的参数训练
train(**config)
```

---

## 📊 策略选择指南

### 我该用哪个策略？

```
┌─────────────────────────────────────────────────────────┐
│ 开始                                                     │
└──────────────┬──────────────────────────────────────────┘
               │
               ▼
         数据量如何？
               │
       ┌───────┼───────┐
       │               │
    <1k/类         >1k/类
       │               │
       ▼               ▼
   【策略1】      有GPU时间吗？
   完全冻结          │
   baseline      ┌───┴───┐
                 │       │
               时间少   时间多
                 │       │
                 ▼       ▼
             【策略2】 【策略3】
             部分微调  全模型微调
          partial_3   full_finetune
```

### 具体建议

| 你的情况 | 推荐策略 | 命令 |
|---------|---------|------|
| 🔍 刚开始测试 | `debug` | `python quick_train.py --strategy debug` |
| 📦 数据少(<10k) | `baseline` | `python quick_train.py --strategy baseline` |
| 📊 中等数据(10k-50k) | `partial_3layers` | `python quick_train.py --strategy partial_3layers` |
| 🎯 大数据(>50k) | `full_finetune` | `python quick_train.py --strategy full_finetune` |
| ⏰ 追求速度 | `baseline` (3分钟/epoch) | - |
| 🏆 追求性能 | `full_finetune` (15分钟/epoch) | - |

---

## 🎛️ 参数调优速查表

### 冻结模型 (baseline)

```python
# 快速验证
EPOCHS = 5
LR = 5e-3
BATCH_SIZE = 64

# 标准训练  ✅ 推荐
EPOCHS = 20
LR = 1e-3
BATCH_SIZE = 32

# 精细调优
EPOCHS = 50
LR = 5e-4
BATCH_SIZE = 16
```

### 部分微调 (partial)

```python
# 解冻层数选择
unfreeze_layers = 3   # 保守，适合中等数据
unfreeze_layers = 6   # 激进，适合大数据
unfreeze_layers = 12  # 接近全微调

# 学习率  ✅ 关键！
LR = 1e-4  # CLIP层学习率（必须低）
HEAD_LR = 1e-3  # 分类头学习率（可以高10倍）
```

### 全模型微调 (full)

```python
# 必须降低学习率！
LR = 1e-5 to 5e-6  # ⚠️ 太高会崩溃

# 必须开启混合精度
USE_AMP = True

# 增加正则化
WEIGHT_DECAY = 5e-4
DROPOUT = 0.3
```

---

## 💡 常见问题

### Q1: 训练Loss不下降？
```python
# 可能原因1: 学习率太低
LR = 1e-3  # 冻结模型可以用较大学习率

# 可能原因2: 数据问题
# 检查: print(next(iter(train_loader))[0].shape)

# 可能原因3: 模型全冻结了
# 检查: sum(p.numel() for p in model.parameters() if p.requires_grad)
```

### Q2: 验证集准确率不升反降？
```python
# 过拟合信号！
# 解决方案:
1. 减少epochs
2. 增加数据增强: USE_AUG = True
3. 增加dropout: nn.Dropout(0.3)
4. 增加weight_decay: WEIGHT_DECAY = 1e-3
```

### Q3: GPU显存不足？
```python
# 方案1: 减小batch size
BATCH_SIZE = 16  # 或更小

# 方案2: 开启混合精度
USE_AMP = True  # 节省约40%显存

# 方案3: 冻结更多层
FREEZE_ENCODER = True  # 节省约60%显存
```

### Q4: 训练太慢？
```python
# 方案1: 冻结CLIP
FREEZE_ENCODER = True  # 加速3-5倍

# 方案2: 减少epochs
EPOCHS = 10  # 往往10-20 epoch就够了

# 方案3: 增大batch size
BATCH_SIZE = 64  # GPU允许的话
```

---

## 📈 预期性能

| 策略 | 10类ImageNet | 训练时间 | GPU显存 |
|------|-------------|---------|---------|
| baseline (冻结) | 85-92% | ~30分钟 | ~4GB |
| partial (3层) | 88-95% | ~2小时 | ~8GB |
| full (全微调) | 90-96% | ~4小时 | ~12GB |

*基于GTX 3090, 每类1300样本, 20-50 epochs*

---

## 🛠️ 实用技巧

### 1. 快速找最佳学习率

```python
# 在strategy_comparison.ipynb中运行
from torch_lr_finder import LRFinder
lr_finder = LRFinder(model, optimizer, criterion)
lr_finder.range_test(train_loader, end_lr=1, num_iter=100)
lr_finder.plot()
```

### 2. 差分学习率（提升微调效果）

```python
from clip_strategies import create_optimizer_with_diff_lr

optimizer = create_optimizer_with_diff_lr(
    model,
    base_lr=1e-4,      # CLIP层用小学习率
    head_lr_mult=10,   # 分类头用大学习率(1e-3)
)
```

### 3. 渐进式解冻（最稳定）

```python
# 阶段1: 只训练分类头
model = CLIPClassifierFrozen(...)
train(model, epochs=5, lr=1e-3)

# 阶段2: 解冻最后几层
for block in model.clip_model.visual.transformer.resblocks[-3:]:
    for p in block.parameters():
        p.requires_grad = True
train(model, epochs=10, lr=1e-4)

# 阶段3: 全部解冻
for p in model.parameters():
    p.requires_grad = True
train(model, epochs=15, lr=1e-5)
```

---

## 📚 更多资源

- **详细策略文档**: `TRAINING_STRATEGIES.md`
- **交互式实验**: 打开 `strategy_comparison.ipynb`
- **代码实现**: 查看 `clip_strategies.py`
- **主训练脚本**: `train_clip_imagenet.py`

---

## 🎯 推荐工作流

```bash
# 1️⃣ 快速验证（5分钟）
python quick_train.py --strategy debug --num_classes 10

# 2️⃣ 标准训练（30分钟）
python quick_train.py --strategy baseline --num_classes 10

# 3️⃣ 如果不满意，提升性能（2小时）
python quick_train.py --strategy partial_3layers --num_classes 10

# 4️⃣ 追求极致（4小时+）
python quick_train.py --strategy full_finetune --num_classes 10 --epochs 50
```

---

**祝训练顺利！** 🚀

如有问题，查看 `TRAINING_STRATEGIES.md` 获取详细说明。
