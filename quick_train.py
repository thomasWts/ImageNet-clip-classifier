"""
快速训练脚本 - 使用预定义策略
用法: python quick_train.py --strategy baseline --num_classes 10
"""

import argparse
from clip_strategies import get_model_and_config, TRAINING_CONFIGS
from train_clip_imagenet import train, set_seed
import torch


def main():
    parser = argparse.ArgumentParser(description='CLIP分类器快速训练')
    
    # 策略选择
    parser.add_argument('--strategy', type=str, default='baseline',
                       choices=list(TRAINING_CONFIGS.keys()),
                       help='训练策略')
    
    # 数据参数
    parser.add_argument('--data_root', type=str, 
                       default=r'g:/Thomas/3_1_project/data/ImageNet-data',
                       help='数据根目录')
    parser.add_argument('--num_classes', type=int, default=10,
                       help='类别数量')
    
    # 覆盖配置（可选）
    parser.add_argument('--epochs', type=int, default=None,
                       help='训练轮数（覆盖配置）')
    parser.add_argument('--lr', type=float, default=None,
                       help='学习率（覆盖配置）')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='批次大小（覆盖配置）')
    
    # 其他
    parser.add_argument('--output_dir', type=str, default='./checkpoints',
                       help='模型保存目录')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--num_workers', type=int, default=0,
                       help='数据加载线程数')
    
    args = parser.parse_args()
    
    # 显示配置信息
    print("\n" + "="*70)
    print(f"训练策略: {args.strategy}")
    print("="*70)
    config_desc = TRAINING_CONFIGS[args.strategy]['description']
    print(f"说明: {config_desc}\n")
    
    # 获取配置
    _, config = get_model_and_config(args.strategy, num_classes=args.num_classes)
    
    # 覆盖参数
    if args.epochs is not None:
        config['epochs'] = args.epochs
        print(f"✓ 覆盖 epochs: {args.epochs}")
    if args.lr is not None:
        config['lr'] = args.lr
        print(f"✓ 覆盖 lr: {args.lr}")
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
        print(f"✓ 覆盖 batch_size: {args.batch_size}")
    
    print("\n最终训练参数:")
    print(f"  Epochs: {config['epochs']}")
    print(f"  学习率: {config['lr']:.0e}")
    print(f"  Batch Size: {config['batch_size']}")
    print(f"  数据增强: {'是' if config['use_aug'] else '否'}")
    print(f"  混合精度: {'是' if config['use_amp'] else '否'}")
    print("="*70 + "\n")
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 确定冻结策略
    freeze_encoder = (args.strategy in ['debug', 'baseline', 'best_quality'])
    
    # 开始训练
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    best_ckpt = train(
        data_root=args.data_root,
        output_dir=f"{args.output_dir}/{args.strategy}",
        device=device,
        num_classes=args.num_classes,
        epochs=config['epochs'],
        lr=config['lr'],
        batch_size=config['batch_size'],
        weight_decay=config['weight_decay'],
        freeze_encoder=freeze_encoder,
        num_workers=args.num_workers,
        seed=args.seed,
        use_amp=config['use_amp'],
        use_aug=config['use_aug'],
    )
    
    print(f"\n{'='*70}")
    print(f"训练完成！")
    print(f"最佳模型: {best_ckpt}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
