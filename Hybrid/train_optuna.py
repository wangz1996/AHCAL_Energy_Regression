#!/usr/bin/env python
# coding: utf-8
"""
使用Optuna进行Hybrid CNN超参数调优脚本
基于现有的train.py，固定使用RelativeErrorLoss损失函数
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import sys
import argparse
import optuna
import pickle
import json
import glob

# 添加当前目录到路径，确保能导入train.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入训练脚本中的必要类和函数
try:
    from train import (
        HybridDataset,
        HybridCNN,
        RelativeErrorLoss,
        find_pt_files
    )
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    print("请确保train.py在同一目录下")
    sys.exit(1)


# 自定义HybridCNN类，允许调整FC层结构和dropout
# 定义在函数外部，避免每次trial重复定义
class CustomHybridCNN(HybridCNN):
    """自定义HybridCNN，允许调整FC层结构和dropout"""
    def __init__(self, fc1_output=512, fc2_output=256, dropout1=0.35, dropout2=0.35):
        super().__init__(input_shape=(40, 18, 18), mlp_feature_dim=120)
        # 重新定义FC层
        cnn_feature_dim = 16 * 4 * 4  # 256
        self.fc1 = nn.Linear(cnn_feature_dim + 120, fc1_output)
        self.dropout1 = nn.Dropout(dropout1)
        self.fc2 = nn.Linear(fc1_output, fc2_output)
        self.dropout2 = nn.Dropout(dropout2)
        self.fc3 = nn.Linear(fc2_output, 1)

def objective(trial, train_dataset, val_dataset, device, max_epochs=100, early_stopping_patience=15):
    """Optuna优化目标函数 - Hybrid CNN版本
    
    Args:
        trial: Optuna trial对象
        train_dataset: 预加载的训练数据集（HybridDataset）
        val_dataset: 预加载的验证数据集（HybridDataset）
        device: 训练设备
        max_epochs: 最大训练轮数
        early_stopping_patience: 早停patience
    
    Returns:
        验证集上的最佳损失值
    """
    
    # 1. 超参数搜索空间
    # 学习率
    lr = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    
    # 权重衰减
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    
    # Batch size（使用分类值，避免过小的值）
    batch_size = trial.suggest_categorical('batch_size', [64, 128, 256, 512])
    
    # Dropout率（全连接层）
    dropout1 = trial.suggest_float('dropout1', 0.1, 0.6)
    dropout2 = trial.suggest_float('dropout2', 0.1, 0.6)
    
    # 全连接层结构（HybridCNN的FC层）
    # fc1输出维度（CNN特征256 + MLP特征120 = 376 -> fc1_output）
    fc1_output = trial.suggest_categorical('fc1_output', [256, 512, 768, 1024])
    # fc2输出维度
    fc2_output = trial.suggest_categorical('fc2_output', [128, 256, 512])
    # 确保fc2 <= fc1_output（递减结构）
    if fc2_output > fc1_output:
        fc2_output = fc1_output // 2
    
    # RelativeErrorLoss 参数（固定值，不参与超参数搜索）
    epsilon = 0.01  # 默认值
    max_loss = 100.0  # 默认值
    
    # 学习率调度器参数
    scheduler_factor = trial.suggest_float('scheduler_factor', 0.1, 0.9)
    scheduler_patience = trial.suggest_int('scheduler_patience', 3, 15)
    
    # 梯度裁剪参数
    max_grad_norm = trial.suggest_float('max_grad_norm', 0.5, 2.0)
    
    print(f"\n🔍 Trial {trial.number}:")
    print(f"  Learning Rate: {lr:.6f}")
    print(f"  Weight Decay: {weight_decay:.6f}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Dropout: ({dropout1:.3f}, {dropout2:.3f})")
    print(f"  FC Layers: 376 -> {fc1_output} -> {fc2_output} -> 1")
    print(f"  Loss: RelativeErrorLoss (epsilon={epsilon}, max_loss={max_loss}) [固定]")
    print(f"  Scheduler (factor, patience): ({scheduler_factor:.2f}, {scheduler_patience})")
    print(f"  Max Grad Norm: {max_grad_norm:.2f}")
    
    # 2. 创建数据加载器（使用预加载的数据集，只根据batch_size创建loader）
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=2,  # 减少workers以节省资源
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # 3. 创建HybridCNN模型（使用预定义的CustomHybridCNN类）
    model = CustomHybridCNN(
        fc1_output=fc1_output,
        fc2_output=fc2_output,
        dropout1=dropout1,
        dropout2=dropout2
    ).to(device)
    
    # 4. 损失函数和优化器（固定使用RelativeErrorLoss）
    criterion = RelativeErrorLoss(epsilon=epsilon, max_loss=max_loss)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)  # 使用AdamW
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=scheduler_factor, 
        patience=scheduler_patience, min_lr=1e-7, verbose=False
    )
    
    # 5. 训练循环（带早停）
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(max_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        
        for voxels, mlp_features, targets in train_loader:
            voxels = voxels.to(device)
            mlp_features = mlp_features.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(voxels, mlp_features)
            loss = criterion(outputs, targets)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            
            optimizer.step()
            epoch_train_loss += loss.item()
        
        # 验证阶段
        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for voxels, mlp_features, targets in val_loader:
                voxels = voxels.to(device)
                mlp_features = mlp_features.to(device)
                targets = targets.to(device)
                outputs = model(voxels, mlp_features)
                loss = criterion(outputs, targets)
                epoch_val_loss += loss.item()
        
        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        
        # 学习率调度
        scheduler.step(avg_val_loss)
        
        # 早停检查
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        # 报告中间结果给Optuna（用于剪枝）
        trial.report(avg_val_loss, epoch)
        
        # 剪枝：如果trial表现不佳，提前停止
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
        
        # 早停
        if patience_counter >= early_stopping_patience:
            break
    
    return best_val_loss


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='使用Optuna进行Hybrid CNN超参数调优')
    parser.add_argument('--data_dir', type=str, default='./', help='PT文件目录')
    parser.add_argument('--pattern', type=str, default='cnn.pt', help='PT文件匹配模式')
    parser.add_argument('--pt_files', type=str, nargs='+', default=None, help='直接指定PT文件路径列表（可选）')
    parser.add_argument('--n_trials', type=int, default=100, help='试验次数')
    parser.add_argument('--max_epochs', type=int, default=50, help='每次试验最大训练轮数')
    parser.add_argument('--early_stopping_patience', type=int, default=10, help='早停patience')
    parser.add_argument('--study_name', type=str, default='hybrid_cnn_hyperparameter_study', help='Optuna study名称')
    parser.add_argument('--storage', type=str, default=None, help='Optuna存储路径（可选，用于持久化study）')
    parser.add_argument('--direction', type=str, default='minimize', choices=['minimize', 'maximize'], 
                       help='优化方向')
    parser.add_argument('--n_jobs', type=int, default=1, help='并行运行的试验数')
    parser.add_argument('--augment', action='store_true', help='启用数据增强')
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 使用设备: {device}")
    print(f"📁 数据目录: {args.data_dir}")
    print(f"🔢 试验次数: {args.n_trials}")
    print(f"⏱️  每次试验最大轮数: {args.max_epochs}")
    print("=" * 60)
    
    # 查找PT文件
    if args.pt_files:
        pt_files = args.pt_files
    else:
        pt_files = find_pt_files(args.data_dir, args.pattern)
    
    if not pt_files:
        print(f"❌ 未找到PT文件: {args.data_dir}/{args.pattern}")
        return
    
    print(f"📁 找到 {len(pt_files)} 个PT文件")
    
    # 预先加载数据集（只加载一次，所有trial共享）
    print(f"\n📁 预先加载数据集（仅一次，这可能需要一些时间）...")
    combined_dataset = HybridDataset(pt_files, augment=False)  # Optuna时先不启用增强以节省时间
    total_size = len(combined_dataset)
    
    # 固定随机种子，确保所有trial使用相同的数据分割
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 计算分割大小 (7:1.5:1.5)
    train_ratio, val_ratio = 0.7, 0.15
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    print(f"📊 数据分割 (固定随机种子=42):")
    print(f"  训练集: {train_size:,} ({train_size/total_size*100:.1f}%)")
    print(f"  验证集: {val_size:,} ({val_size/total_size*100:.1f}%)")
    print(f"  测试集: {test_size:,} ({test_size/total_size*100:.1f}%)")
    
    # 随机分割索引（使用固定种子）
    indices = torch.randperm(total_size)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    
    # 创建子数据集（使用索引切片，避免重复加载）
    train_dataset = torch.utils.data.Subset(combined_dataset, train_indices.tolist())
    val_dataset = torch.utils.data.Subset(combined_dataset, val_indices.tolist())
    
    print(f"✅ 数据集预加载完成，所有trial将使用相同的数据分割\n")
    
    # 创建Optuna study
    if args.storage:
        study = optuna.create_study(
            study_name=args.study_name,
            storage=args.storage,
            load_if_exists=True,
            direction=args.direction,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )
        print(f"📊 加载已有study或创建新study: {args.study_name}")
    else:
        study = optuna.create_study(
            direction=args.direction,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )
        print(f"📊 创建新study")
    
    # 优化（传入预加载的数据集）
    print(f"\n🚀 开始超参数优化...")
    study.optimize(
        lambda trial: objective(trial, train_dataset, val_dataset, device, args.max_epochs, args.early_stopping_patience),
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
        show_progress_bar=True
    )
    
    # 打印结果
    print("\n" + "=" * 60)
    print("📊 优化完成!")
    print("=" * 60)
    
    print(f"\n🏆 最佳试验:")
    print(f"  试验编号: {study.best_trial.number}")
    print(f"  最佳验证损失: {study.best_value:.6f}")
    
    print(f"\n📋 最佳超参数:")
    for key, value in study.best_trial.params.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")
    
    # 保存结果
    output_dir = f"./output_optuna_{args.study_name}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存study
    with open(os.path.join(output_dir, 'study.pkl'), 'wb') as f:
        pickle.dump(study, f)
    
    # 保存最佳参数
    best_params_file = os.path.join(output_dir, 'best_params.txt')
    with open(best_params_file, 'w') as f:
        f.write("最佳超参数:\n")
        f.write("=" * 50 + "\n")
        f.write(f"最佳验证损失: {study.best_value:.6f}\n")
        f.write(f"试验编号: {study.best_trial.number}\n\n")
        f.write("参数列表:\n")
        for key, value in study.best_trial.params.items():
            if isinstance(value, float):
                f.write(f"{key}: {value:.6f}\n")
            else:
                f.write(f"{key}: {value}\n")
    
    print(f"\n💾 结果已保存到: {output_dir}/")
    print(f"  - study.pkl: Optuna study对象")
    print(f"  - best_params.txt: 最佳超参数")
    
    # 可视化（如果安装了plotly）
    try:
        import plotly
        
        print(f"\n📈 生成可视化图表...")
        
        # 优化历史
        fig1 = optuna.visualization.plot_optimization_history(study)
        fig1.write_html(os.path.join(output_dir, 'optimization_history.html'))
        
        # 参数重要性
        try:
            fig2 = optuna.visualization.plot_param_importances(study)
            fig2.write_html(os.path.join(output_dir, 'param_importances.html'))
        except:
            print("  ⚠️  无法生成参数重要性图（可能试验数不足）")
        
        # 参数关系
        try:
            fig3 = optuna.visualization.plot_parallel_coordinate(study)
            fig3.write_html(os.path.join(output_dir, 'parallel_coordinate.html'))
        except:
            print("  ⚠️  无法生成平行坐标图")
        
        print(f"✅ 可视化图表已保存到: {output_dir}/")
        
    except ImportError:
        print("  ⚠️  plotly未安装，跳过可视化")
    
    # 保存最佳参数为Python字典，方便直接使用
    best_params_dict = {
        'learning_rate': study.best_trial.params['learning_rate'],
        'weight_decay': study.best_trial.params['weight_decay'],
        'batch_size': int(study.best_trial.params['batch_size']),
        'dropout1': study.best_trial.params['dropout1'],
        'dropout2': study.best_trial.params['dropout2'],
        'fc1_output': int(study.best_trial.params['fc1_output']),
        'fc2_output': int(study.best_trial.params['fc2_output']),
        'use_relative_loss': True,  # 固定使用RelativeErrorLoss
        'epsilon': 0.01,  # 固定值
        'max_loss': 100.0,  # 固定值
        'scheduler_factor': study.best_trial.params['scheduler_factor'],
        'scheduler_patience': int(study.best_trial.params['scheduler_patience']),
        'max_grad_norm': study.best_trial.params['max_grad_norm'],
        'best_val_loss': study.best_value
    }
    
    with open(os.path.join(output_dir, 'best_params.json'), 'w') as f:
        json.dump(best_params_dict, f, indent=2)
    
    # 打印使用最佳参数训练的命令
    print(f"\n💡 使用最佳参数训练模型的建议:")
    print(f"  根据保存的best_params.json手动修改train.py中的参数")
    print(f"\n最佳参数摘要:")
    print(f"  learning_rate: {study.best_trial.params['learning_rate']:.6f}")
    print(f"  weight_decay: {study.best_trial.params['weight_decay']:.6f}")
    print(f"  batch_size: {int(study.best_trial.params['batch_size'])}")
    print(f"  dropout: ({study.best_trial.params['dropout1']:.3f}, {study.best_trial.params['dropout2']:.3f})")
    print(f"  FC结构: 376 -> {int(study.best_trial.params['fc1_output'])} -> {int(study.best_trial.params['fc2_output'])} -> 1")
    print(f"  损失函数: RelativeErrorLoss (epsilon=0.01, max_loss=100.0) [固定]")
    print(f"  scheduler_factor: {study.best_trial.params['scheduler_factor']:.3f}")
    print(f"  scheduler_patience: {int(study.best_trial.params['scheduler_patience'])}")
    print(f"  max_grad_norm: {study.best_trial.params['max_grad_norm']:.2f}")


if __name__ == "__main__":
    main()

