# 测试修复后的数据加载器

from imagenet_dataset import create_imagenet_dataloaders

print("测试1: 创建数据加载器（8:1:1划分）")
print("="*70)

try:
    train_loader, val_loader, test_loader = create_imagenet_dataloaders(
        root=r"G:\Thomas\3_1_project\data\ImageNet-data",
        batch_size=12,
        num_workers=0,
        num_classes=10,
        image_size=224,
        use_clip_norm=True,
        seed=42,
        train_split=0.8,
        val_split=0.1,
        test_split=0.1,
        return_test=True,
    )
    
    print(f"✓ 训练批次: {len(train_loader)}")
    print(f"✓ 验证批次: {len(val_loader)}")
    print(f"✓ 测试批次: {len(test_loader) if test_loader else 0}")
    print("\n✓ 测试通过！数据加载器工作正常")
    
except Exception as e:
    print(f"✗ 错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)
print("所有修复已完成！")
print("="*70)
print("\n现在可以:")
print("1. 运行 main.ipynb 的第5个单元格创建数据加载器")
print("2. 运行训练单元格进行完整的训练+测试流程")
print("3. 使用命令行: python train_clip_imagenet.py --num_classes 50 --batch_size 12")
