#!/usr/bin/env python3
"""
复制 Potsdam 数据集，并从 test 集中随机选择 15% 的样本复制到 train 集中
"""

import os
import shutil
import random
from pathlib import Path

def copy_potsdam_dataset(source_dir, target_dir, force=False):
    """复制整个 Potsdam 数据集"""
    print(f"📁 正在复制数据集: {source_dir} -> {target_dir}")
    
    if os.path.exists(target_dir):
        if force:
            print(f"⚠️  目标目录已存在，正在删除...")
            shutil.rmtree(target_dir)
        else:
            print(f"⚠️  目标目录 {target_dir} 已存在，跳过复制")
            return True
    
    # 复制整个目录
    shutil.copytree(source_dir, target_dir)
    print(f"✅ 数据集复制完成: {target_dir}")
    return True

def move_test_samples_to_train(source_test_dir, target_train_dir, ratio=0.15):
    """
    从 test 集中随机选择指定比例的样本，复制到 train 集中
    
    Args:
        source_test_dir: 源 test 目录路径
        target_train_dir: 目标 train 目录路径
        ratio: 选择的比例（默认 0.15，即 15%）
    """
    print(f"\n🔄 开始从 test 集选择 {ratio*100:.1f}% 的样本复制到 train 集...")
    
    # 获取 test 集中的所有图像文件
    test_images_dir = os.path.join(source_test_dir, 'images_1024')
    test_masks_dir = os.path.join(source_test_dir, 'masks_1024')
    
    if not os.path.exists(test_images_dir) or not os.path.exists(test_masks_dir):
        print(f"❌ 错误: test 集目录不存在")
        print(f"   images: {test_images_dir}")
        print(f"   masks: {test_masks_dir}")
        return False
    
    # 获取所有图像文件名（不含路径）- 支持 .png 和 .tif 格式
    image_files = [f for f in os.listdir(test_images_dir) 
                   if f.endswith('.png') or f.endswith('.tif')]
    total_images = len(image_files)
    
    if total_images == 0:
        print("❌ 错误: test 集中没有找到图像文件")
        return False
    
    # 计算需要选择的样本数量
    num_samples = max(1, int(total_images * ratio))
    print(f"   总样本数: {total_images}")
    print(f"   选择样本数: {num_samples} ({num_samples/total_images*100:.1f}%)")
    
    # 随机选择样本
    random.seed(42)  # 设置随机种子以保证可重复性
    selected_files = random.sample(image_files, num_samples)
    print(f"   ✅ 已随机选择 {len(selected_files)} 个样本")
    
    # 目标目录
    target_images_dir = os.path.join(target_train_dir, 'images_1024')
    target_masks_dir = os.path.join(target_train_dir, 'masks_1024')
    
    # 确保目标目录存在
    os.makedirs(target_images_dir, exist_ok=True)
    os.makedirs(target_masks_dir, exist_ok=True)
    
    # 复制选中的文件
    copied_images = 0
    copied_masks = 0
    
    for filename in selected_files:
        # 复制图像
        src_image = os.path.join(test_images_dir, filename)
        dst_image = os.path.join(target_images_dir, filename)
        if os.path.exists(src_image):
            shutil.copy2(src_image, dst_image)
            copied_images += 1
        
        # 复制掩码 - 图像可能是 .tif，但掩码是 .png，需要转换文件名
        mask_filename = filename
        if filename.endswith('.tif'):
            mask_filename = filename.replace('.tif', '.png')
        
        src_mask = os.path.join(test_masks_dir, mask_filename)
        dst_mask = os.path.join(target_masks_dir, mask_filename)
        if os.path.exists(src_mask):
            shutil.copy2(src_mask, dst_mask)
            copied_masks += 1
    
    print(f"\n✅ 复制完成:")
    print(f"   图像: {copied_images}/{len(selected_files)}")
    print(f"   掩码: {copied_masks}/{len(selected_files)}")
    
    return True

def main():
    # 路径配置
    base_dir = Path(__file__).parent.parent
    source_dir = base_dir / 'data' / 'potsdam'
    target_dir = base_dir / 'data' / 'potsdam_copy'
    
    # 检查源目录是否存在
    if not source_dir.exists():
        print(f"❌ 错误: 源目录不存在: {source_dir}")
        return
    
    # 1. 复制数据集（如果已存在则删除重新复制）
    if not copy_potsdam_dataset(str(source_dir), str(target_dir), force=True):
        return
    
    # 2. 从 test 集选择样本复制到 train 集
    source_test_dir = target_dir / 'test'
    target_train_dir = target_dir / 'train'
    
    if not move_test_samples_to_train(str(source_test_dir), str(target_train_dir), ratio=0.15):
        return
    
    # 3. 统计结果
    print("\n" + "="*60)
    print("📊 最终统计:")
    print("="*60)
    
    # 统计 train 集 - 支持 .png 和 .tif 格式
    train_images_png = len(list((target_train_dir / 'images_1024').glob('*.png')))
    train_images_tif = len(list((target_train_dir / 'images_1024').glob('*.tif')))
    train_images = train_images_png + train_images_tif
    train_masks = len(list((target_train_dir / 'masks_1024').glob('*.png')))
    print(f"Train 集:")
    print(f"  图像: {train_images} 张 ({train_images_png} PNG, {train_images_tif} TIF)")
    print(f"  掩码: {train_masks} 张")
    
    # 统计 test 集 - 支持 .png 和 .tif 格式
    test_images_png = len(list((source_test_dir / 'images_1024').glob('*.png')))
    test_images_tif = len(list((source_test_dir / 'images_1024').glob('*.tif')))
    test_images = test_images_png + test_images_tif
    test_masks = len(list((source_test_dir / 'masks_1024').glob('*.png')))
    print(f"Test 集:")
    print(f"  图像: {test_images} 张 ({test_images_png} PNG, {test_images_tif} TIF)")
    print(f"  掩码: {test_masks} 张")
    
    print(f"\n✅ 所有操作完成！")
    print(f"📁 新数据集位置: {target_dir}")

if __name__ == '__main__':
    main()

