"""
快速测试：验证模块重新加载和新参数
"""
import importlib
import imagenet_dataset

# 重新加载模块
importlib.reload(imagenet_dataset)

# 检查函数签名
import inspect
sig = inspect.signature(imagenet_dataset.create_imagenet_dataloaders)
params = list(sig.parameters.keys())

print("✓ 模块已重新加载")
print(f"✓ 函数参数列表 ({len(params)} 个):")
for i, param in enumerate(params, 1):
    print(f"  {i}. {param}")

# 检查关键参数
required_params = ['train_split', 'val_split', 'test_split', 'return_test']
missing = [p for p in required_params if p not in params]

if missing:
    print(f"\n❌ 缺少参数: {missing}")
else:
    print(f"\n✓ 所有关键参数都存在: {required_params}")
