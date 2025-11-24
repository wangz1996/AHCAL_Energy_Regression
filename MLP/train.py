#!/usr/bin/env python
# coding: utf-8
"""
基于PT文件的MLP训练脚本
支持直接读取预处理好的pt文件进行MLP模型训练
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import os
import sys
import argparse
from tqdm import tqdm

def denormalize_energy(normalized_E, min_val, max_val):
    """反归一化能量 - 从[0,1]范围反归一化到原始范围"""
    return normalized_E * (max_val - min_val) + min_val

def load_model_weights(model_path, model, device):
    """从best_model.pth文件加载模型权重（仅权重，不包含训练状态）
    
    Returns:
        bool: 如果成功加载返回True，如果文件不存在返回False
    """
    if not os.path.exists(model_path):
        print(f"⚠️  模型权重文件不存在: {model_path}")
        print(f"   将从头开始训练新模型")
        return False
    
    print(f"📦 加载模型权重: {model_path}")
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # 检查是否是完整的checkpoint还是只有权重
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # 完整的checkpoint格式
            model.load_state_dict(checkpoint['model_state_dict'])
            print("✅ 从checkpoint格式加载模型权重")
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            # 另一种checkpoint格式
            model.load_state_dict(checkpoint['state_dict'])
            print("✅ 从state_dict格式加载模型权重")
        else:
            # 直接是模型权重
            model.load_state_dict(checkpoint)
            print("✅ 直接加载模型权重")
        
        print(f"✅ 模型权重加载成功!")
        print(f"   注意: 优化器和学习率调度器状态将重新初始化")
        return True
        
    except Exception as e:
        print(f"⚠️  加载模型权重失败: {e}")
        print(f"   将从头开始训练新模型")
        return False

class PTMLPDataset(Dataset):
    """基于PT文件的MLP数据集 - 优化版本，只加载一次数据"""
    
    def __init__(self, pt_file, indices=None):
        """
        Args:
            pt_file: PT文件路径
            indices: 数据索引列表，用于数据分割
        """
        self.pt_file = pt_file
        
        print(f"📁 加载PT文件: {pt_file}")
        data = torch.load(pt_file, map_location='cpu')
        
        # 适配新的数据格式: {'E': ..., 'N': ..., 'EoN': ..., 'sumE': ..., 'Truth_KE': ...}
        if 'E' in data and 'N' in data and 'EoN' in data and 'Truth_KE' in data:
            # 新格式：将E, N, EoN合并为特征，Truth_KE作为目标
            E = data['E']  # Shape: (n_samples, 40)
            N = data['N']  # Shape: (n_samples, 40) 
            EoN = data['EoN']  # Shape: (n_samples, 40)
            Truth_KE = data['Truth_KE']  # Shape: (n_samples,)
            
            # 加载总能量（如果存在）
            if 'sumE' in data:
                sumE = data['sumE']  # Shape: (n_samples,)
                # 合并特征: [E, N, EoN, sumE] -> (n_samples, 121)
                self.features = torch.cat([E, N, EoN, sumE.unsqueeze(1)], dim=1)
            else:
                # 向后兼容：如果没有sumE，使用零填充
                print("⚠️  数据中没有sumE字段，将使用零填充")
                sumE = torch.zeros(len(Truth_KE), dtype=torch.float32)
                self.features = torch.cat([E, N, EoN, sumE.unsqueeze(1)], dim=1)
            
            self.targets = Truth_KE
            
            # 保存原始数据范围用于反归一化
            self.original_ranges = {
                'E_min': E.min().item(), 'E_max': E.max().item(),
                'N_min': N.min().item(), 'N_max': N.max().item(), 
                'EoN_min': EoN.min().item(), 'EoN_max': EoN.max().item(),
                'sumE_min': sumE.min().item() if 'sumE' in data else 0.0,
                'sumE_max': sumE.max().item() if 'sumE' in data else 2200.0,
                'Truth_KE_min': Truth_KE.min().item(), 'Truth_KE_max': Truth_KE.max().item()
            }
            
        else:
            # 旧格式：直接使用features和targets
            self.features = data['features']
            self.targets = data['targets']
            self.original_ranges = data.get('original_ranges', {})
        
        self.metadata = data.get('metadata', [])
        self.config = data.get('config', {})
        
        # 设置索引
        if indices is not None:
            self.indices = indices
        else:
            self.indices = list(range(len(self.features)))
        
        print(f"✅ 数据集加载完成")
        print(f"  总样本数: {len(self.features):,}")
        print(f"  特征维度: {self.features.shape}")
        print(f"  目标维度: {self.targets.shape}")
        print(f"  特征范围: [{self.features.min():.4f}, {self.features.max():.4f}]")
        print(f"  目标范围: [{self.targets.min():.4f}, {self.targets.max():.4f}]")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        features = self.features[real_idx].to(torch.float32)
        target = self.targets[real_idx].to(torch.float32)
        return features, target

class CombinedPTMLPDataset(Dataset):
    """合并的PT文件数据集 - 只加载一次，支持随机分割"""
    
    def __init__(self, pt_file):
        """
        Args:
            pt_file: PT文件路径
        """
        self.pt_file = pt_file
        
        print(f"📁 加载PT文件: {pt_file}")
        data = torch.load(pt_file, map_location='cpu')
        
        # 适配新的数据格式: {'E': ..., 'N': ..., 'EoN': ..., 'sumE': ..., 'Truth_KE': ...}
        if 'E' in data and 'N' in data and 'EoN' in data and 'Truth_KE' in data:
            # 新格式：将E, N, EoN合并为特征，Truth_KE作为目标
            E = data['E']  # Shape: (n_samples, 40)
            N = data['N']  # Shape: (n_samples, 40) 
            EoN = data['EoN']  # Shape: (n_samples, 40)
            Truth_KE = data['Truth_KE']  # Shape: (n_samples,)
            
            # 加载总能量（如果存在）
            if 'sumE' in data:
                sumE = data['sumE']  # Shape: (n_samples,)
                # 合并特征: [E, N, EoN, sumE] -> (n_samples, 121)
                self.features = torch.cat([E, N, EoN, sumE.unsqueeze(1)], dim=1)
            else:
                # 向后兼容：如果没有sumE，使用零填充
                print("⚠️  数据中没有sumE字段，将使用零填充")
                sumE = torch.zeros(len(Truth_KE), dtype=torch.float32)
                self.features = torch.cat([E, N, EoN, sumE.unsqueeze(1)], dim=1)
            
            self.targets = Truth_KE
            
            # 保存原始数据范围用于反归一化
            self.original_ranges = {
                'E_min': E.min().item(), 'E_max': E.max().item(),
                'N_min': N.min().item(), 'N_max': N.max().item(), 
                'EoN_min': EoN.min().item(), 'EoN_max': EoN.max().item(),
                'sumE_min': sumE.min().item() if 'sumE' in data else 0.0,
                'sumE_max': sumE.max().item() if 'sumE' in data else 2200.0,
                'Truth_KE_min': Truth_KE.min().item(), 'Truth_KE_max': Truth_KE.max().item()
            }
            
        else:
            # 旧格式：直接使用features和targets
            self.features = data['features']
            self.targets = data['targets']
            self.original_ranges = data.get('original_ranges', {})
        
        self.metadata = data.get('metadata', [])
        self.config = data.get('config', {})
        
        print(f"✅ 数据集加载完成")
        print(f"  总样本数: {len(self.features):,}")
        print(f"  特征维度: {self.features.shape}")
        print(f"  目标维度: {self.targets.shape}")
        print(f"  特征范围: [{self.features.min():.4f}, {self.features.max():.4f}]")
        print(f"  目标范围: [{self.targets.min():.4f}, {self.targets.max():.4f}]")
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        features = self.features[idx].to(torch.float32)
        target = self.targets[idx].to(torch.float32)
        return features, target

class SimpleMLP(nn.Module):
    """3层MLP模型（无残差连接）"""
    
    def __init__(self, input_size=120, hidden_sizes=[256, 128, 64], dropout=0.05):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        
        # 存储每一层的模块
        self.layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_sizes):
            # Linear层
            self.layers.append(nn.Linear(prev_size, hidden_size))
            
            # 激活函数和Dropout
            self.activations.append(nn.ReLU())
            self.dropouts.append(nn.Dropout(dropout))
            
            prev_size = hidden_size
        
        # 输出层
        self.output_layer = nn.Linear(prev_size, 1)
    
    def forward(self, x):
        # 从输入开始
        current = x
        
        # 逐层处理（无残差连接）
        for i in range(len(self.layers)):
            # Linear层
            current = self.layers[i](current)
            
            # 激活函数和Dropout
            current = self.activations[i](current)
            current = self.dropouts[i](current)
        
        # 输出层
        output = self.output_layer(current)
        
        return output.squeeze(-1)

class RelativeErrorLoss(nn.Module):
    """相对误差损失函数 - 使用 err^2/target^2 形式
    原始相对误差损失，不包含任何先验
    """
    def __init__(self, epsilon=0.01):
        """
        Args:
            epsilon: 防止除零的常数
        """
        super().__init__()
        self.epsilon = epsilon
    
    def forward(self, pred, target):
        error = target - pred
        
        # 计算损失: error^2 / target^2
        # 添加epsilon防止除零
        loss = error.pow(2) / (target.pow(2) + self.epsilon)
        
        return torch.mean(loss)

def create_dataloaders(pt_file, train_ratio=0.7, val_ratio=0.15, batch_size=32, num_workers=4):
    """创建数据加载器 - 优化版本，只加载一次数据，7:1.5:1.5分割"""
    
    # 创建合并数据集（只加载一次）
    print(f"🔄 创建合并数据集...")
    combined_dataset = CombinedPTMLPDataset(pt_file)
    total_size = len(combined_dataset)
    
    # 计算分割大小 (7:1.5:1.5)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    print(f"📊 数据分割 (7:1.5:1.5):")
    print(f"  训练集: {train_size:,} ({train_size/total_size*100:.1f}%)")
    print(f"  验证集: {val_size:,} ({val_size/total_size*100:.1f}%)")
    print(f"  测试集: {test_size:,} ({test_size/total_size*100:.1f}%)")
    
    # 随机分割索引
    indices = torch.randperm(total_size)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # 创建子数据集（使用索引切片，避免重复加载）
    train_dataset = torch.utils.data.Subset(combined_dataset, train_indices.tolist())
    val_dataset = torch.utils.data.Subset(combined_dataset, val_indices.tolist())
    test_dataset = torch.utils.data.Subset(combined_dataset, test_indices.tolist())
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    print(f"✅ 数据加载器创建完成")
    print(f"  训练集: {len(train_dataset):,} 样本")
    print(f"  验证集: {len(val_dataset):,} 样本")
    print(f"  测试集: {len(test_dataset):,} 样本")
    
    return train_loader, val_loader, test_loader

def train_model(train_loader, val_loader, model, device, num_epochs=200, model_name="pt_mlp", resume_from=None,
                lr=0.0003, weight_decay=4e-5, rel_error_epsilon=0.01,
                scheduler_type='plateau', scheduler_factor=0.5, scheduler_patience=10, scheduler_min_lr=1e-6,
                scheduler_T_max=200, scheduler_step_size=30, scheduler_gamma=0.1, early_stop_patience=20):
    """训练MLP模型
    
    Args:
        resume_from: best_model.pth文件路径，如果提供则只加载模型权重继续训练
        lr: 学习率
        weight_decay: 权重衰减
        rel_error_epsilon: 相对误差损失的epsilon参数
        scheduler_type: 学习率调度器类型 ('plateau', 'cosine', 'step', 'exponential')
        scheduler_factor: 学习率调度器的衰减因子（plateau/step/exponential使用）
        scheduler_patience: 学习率调度器的patience（plateau使用）
        scheduler_min_lr: 学习率调度器的最小学习率（plateau使用）
        scheduler_T_max: CosineAnnealingLR的T_max参数
        scheduler_step_size: StepLR的step_size参数
        scheduler_gamma: StepLR/ExponentialLR的gamma参数
        early_stop_patience: 早停的patience
    """
    
    # 创建输出目录
    output_dir = f"./output_{model_name}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 损失函数和优化器 - 使用相对误差损失 err^2/target
    criterion = RelativeErrorLoss(epsilon=rel_error_epsilon)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 根据scheduler_type创建不同的学习率调度器
    if scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=scheduler_factor, patience=scheduler_patience, 
            min_lr=scheduler_min_lr, verbose=True
        )
        scheduler_name = f"ReduceLROnPlateau (factor={scheduler_factor}, patience={scheduler_patience}, min_lr={scheduler_min_lr})"
    elif scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=scheduler_T_max, eta_min=scheduler_min_lr
        )
        scheduler_name = f"CosineAnnealingLR (T_max={scheduler_T_max}, eta_min={scheduler_min_lr})"
    elif scheduler_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma
        )
        scheduler_name = f"StepLR (step_size={scheduler_step_size}, gamma={scheduler_gamma})"
    elif scheduler_type == 'exponential':
        scheduler = optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=scheduler_gamma
        )
        scheduler_name = f"ExponentialLR (gamma={scheduler_gamma})"
    else:
        raise ValueError(f"未知的scheduler类型: {scheduler_type}")
    
    # 训练记录
    train_losses = []
    val_losses = []
    
    # 如果提供了模型权重路径，尝试加载模型权重（不加载训练状态）
    if resume_from is not None:
        loaded = load_model_weights(resume_from, model, device)
        if loaded:
            print(f"📋 仅加载模型权重，训练状态将重新初始化")
    
    print(f"🚀 开始训练MLP模型...")
    print(f"设备: {device}")
    print(f"模型参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"训练样本: {len(train_loader.dataset):,}")
    print(f"验证样本: {len(val_loader.dataset):,}")
    print(f"学习率: {lr}")
    print(f"权重衰减: {weight_decay}")
    print(f"损失函数: RelativeErrorLoss (err^2/target, epsilon={rel_error_epsilon})")
    print(f"学习率调度: {scheduler_name}")
    print(f"早停耐心值: {early_stop_patience}")
    
    start_time = time.time()
    best_val_loss = float('inf')
    patience = early_stop_patience
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        train_preds = []
        train_targets = []
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch_idx, (features, targets) in enumerate(train_pbar):
            features, targets = features.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, targets)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            epoch_train_loss += loss.item()
            
            # 收集预测值和目标值用于计算指标（每10个epoch或最后一个epoch计算）
            if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
                train_preds.append(outputs.detach().cpu().numpy())
                train_targets.append(targets.detach().cpu().numpy())
            
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.6f}',
                'Avg Loss': f'{epoch_train_loss/(batch_idx+1):.6f}'
            })
        
        # 验证阶段
        model.eval()
        epoch_val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for features, targets in val_pbar:
                features, targets = features.to(device), targets.to(device)
                outputs = model(features)
                loss = criterion(outputs, targets)
                epoch_val_loss += loss.item()
                
                # 收集预测值和目标值用于计算指标
                val_preds.append(outputs.detach().cpu().numpy())
                val_targets.append(targets.detach().cpu().numpy())
                
                val_pbar.set_postfix({'Val Loss': f'{loss.item():.6f}'})
        
        # 计算平均损失
        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        # 计算指标
        # 训练集指标（每10个epoch或最后一个epoch计算）
        if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
            train_preds_all = np.concatenate(train_preds)
            train_targets_all = np.concatenate(train_targets)
            train_mae = mean_absolute_error(train_targets_all, train_preds_all)
            train_rmse = np.sqrt(mean_squared_error(train_targets_all, train_preds_all))
            train_r2 = r2_score(train_targets_all, train_preds_all)
        else:
            train_mae = train_rmse = train_r2 = None
        
        # 验证集指标（每个epoch都计算）
        val_preds_all = np.concatenate(val_preds)
        val_targets_all = np.concatenate(val_targets)
        val_mae = mean_absolute_error(val_targets_all, val_preds_all)
        val_rmse = np.sqrt(mean_squared_error(val_targets_all, val_preds_all))
        val_r2 = r2_score(val_targets_all, val_preds_all)
        
        # 学习率调度 - 根据scheduler类型选择传入参数
        if scheduler_type == 'plateau':
            scheduler.step(avg_val_loss)  # ReduceLROnPlateau需要传入验证损失
        else:
            scheduler.step()  # 其他scheduler只需要调用step()
        
        # 早停检查
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
            print(f"✅ 新最佳模型已保存 (Val Loss: {avg_val_loss:.6f})")
        else:
            patience_counter += 1
        
        # 打印进度（包含指标）
        current_lr = optimizer.param_groups[0]['lr']
        elapsed_time = time.time() - start_time
        
        if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
            # 每10个epoch或最后一个epoch：打印完整指标（包括训练集）
            print(f"\nEpoch [{epoch+1}/{num_epochs}]")
            print(f"  Train - Loss: {avg_train_loss:.6f}, MAE: {train_mae:.6f}, RMSE: {train_rmse:.6f}, R²: {train_r2:.6f}")
            print(f"  Val   - Loss: {avg_val_loss:.6f}, MAE: {val_mae:.6f}, RMSE: {val_rmse:.6f}, R²: {val_r2:.6f}")
            print(f"  LR: {current_lr:.6f}, Time: {elapsed_time:.1f}s")
        else:
            # 其他epoch：只打印验证集指标
            print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, "
                  f"Val Loss: {avg_val_loss:.6f}, Val MAE: {val_mae:.6f}, Val RMSE: {val_rmse:.6f}, Val R²: {val_r2:.6f}, "
                  f"LR: {current_lr:.6f}")
        
        # 早停
        if patience_counter >= patience:
            print(f"⏹️  早停于第 {epoch+1} 轮")
            break
    
    total_time = time.time() - start_time
    print(f"🎉 训练完成! 总时间: {total_time:.1f}秒")
    
    # 绘制训练曲线
    plot_training_curves(train_losses, val_losses, output_dir)
    
    return train_losses, val_losses

def plot_training_curves(train_losses, val_losses, output_dir):
    """绘制训练曲线"""
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss', alpha=0.8)
    plt.plot(val_losses, label='Validation Loss', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='Training Loss', alpha=0.8)
    plt.plot(val_losses, label='Validation Loss', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Log Scale)')
    plt.title('Training and Validation Loss (Log Scale)')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

def evaluate_model(model, test_loader, device, model_name="pt_mlp", original_ranges=None):
    """评估MLP模型"""
    model.eval()
    y_true = []
    y_pred = []
    
    print("🔍 评估模型...")
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Evaluating")
        for features, targets in test_pbar:
            features = features.to(device)
            targets = targets.to(device)
            outputs = model(features)
            
            y_true.extend(targets.cpu().numpy())
            y_pred.extend(outputs.cpu().numpy())
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 反归一化 - 使用保存的原始范围
    if original_ranges and 'Truth_KE_min' in original_ranges and 'Truth_KE_max' in original_ranges:
        truth_ke_min = original_ranges['Truth_KE_min']
        truth_ke_max = original_ranges['Truth_KE_max']
        y_true_denorm = denormalize_energy(y_true, truth_ke_min, truth_ke_max)
        y_pred_denorm = denormalize_energy(y_pred, truth_ke_min, truth_ke_max)
    else:
        # 如果没有原始范围信息，使用默认范围
        truth_ke_min, truth_ke_max = 1000.0, 120000.0
        y_true_denorm = denormalize_energy(y_true, truth_ke_min, truth_ke_max)
        y_pred_denorm = denormalize_energy(y_pred, truth_ke_min, truth_ke_max)
    
    # 计算指标
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # 反归一化后的指标
    mse_denorm = mean_squared_error(y_true_denorm, y_pred_denorm)
    rmse_denorm = np.sqrt(mse_denorm)
    mae_denorm = mean_absolute_error(y_true_denorm, y_pred_denorm)
    r2_denorm = r2_score(y_true_denorm, y_pred_denorm)
    
    print(f"\n📊 {model_name.upper()} 评估结果:")
    print("=" * 50)
    print("归一化 (0-1范围):")
    print(f"MSE  = {mse:.6f}")
    print(f"RMSE = {rmse:.6f}")
    print(f"MAE  = {mae:.6f}")
    print(f"R²   = {r2:.4f}")
    print("\n反归一化 (GeV范围):")
    print(f"MSE  = {mse_denorm:.2f}")
    print(f"RMSE = {rmse_denorm:.2f}")
    print(f"MAE  = {mae_denorm:.2f}")
    print(f"R²   = {r2_denorm:.4f}")
    
    # 绘制评估结果
    plot_evaluation_results(y_true, y_pred, y_true_denorm, y_pred_denorm, model_name)
    
    return {
        'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2,
        'mse_denorm': mse_denorm, 'rmse_denorm': rmse_denorm, 
        'mae_denorm': mae_denorm, 'r2_denorm': r2_denorm
    }

def plot_evaluation_results(y_true, y_pred, y_true_denorm, y_pred_denorm, model_name):
    """绘制评估结果 - 使用密度图显示点的分布"""
    plt.figure(figsize=(18, 6))
    
    # 归一化结果 - 使用hexbin显示密度
    plt.subplot(1, 3, 1)
    plt.hexbin(y_true, y_pred, gridsize=50, cmap='Blues', alpha=0.8)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (Normalized)")
    plt.ylabel("Predicted Energy (Normalized)")
    plt.title(f"{model_name.upper()}: Prediction vs Truth (Density)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 反归一化结果 - 使用hexbin显示密度
    plt.subplot(1, 3, 2)
    plt.hexbin(y_true_denorm, y_pred_denorm, gridsize=50, cmap='Reds', alpha=0.8)
    plt.plot([y_true_denorm.min(), y_true_denorm.max()], 
             [y_true_denorm.min(), y_true_denorm.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (GeV)")
    plt.ylabel("Predicted Energy (GeV)")
    plt.title(f"{model_name.upper()}: Prediction vs Truth (GeV, Density)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 残差分布 - 使用更详细的直方图
    residuals = y_pred - y_true
    residuals_denorm = y_pred_denorm - y_true_denorm
    
    plt.subplot(1, 3, 3)
    # 归一化残差
    plt.hist(residuals, bins=50, alpha=0.6, color='blue', label='Normalized Residuals', density=True)
    # 反归一化残差（缩放显示）
    residuals_denorm_scaled = residuals_denorm / np.std(residuals_denorm) * np.std(residuals)
    plt.hist(residuals_denorm_scaled, bins=50, alpha=0.6, color='red', label='Denormalized Residuals (scaled)', density=True)
    
    plt.axvline(0, color='black', linestyle='--', lw=2, label='Perfect Prediction')
    plt.xlabel("Residuals")
    plt.ylabel("Density")
    plt.title(f"{model_name.upper()}: Residual Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'./output_{model_name}/evaluation_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 创建额外的密度图
    plot_density_comparison(y_true_denorm, y_pred_denorm, model_name)

def plot_density_comparison(y_true_denorm, y_pred_denorm, model_name):
    """绘制详细的密度比较图"""
    from scipy.stats import gaussian_kde
    
    plt.figure(figsize=(15, 10))
    
    # 1. 2D密度图
    plt.subplot(2, 3, 1)
    plt.hexbin(y_true_denorm, y_pred_denorm, gridsize=60, cmap='viridis', alpha=0.8)
    plt.plot([y_true_denorm.min(), y_true_denorm.max()], 
             [y_true_denorm.min(), y_true_denorm.max()], 'r--', lw=2)
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (GeV)")
    plt.ylabel("Predicted Energy (GeV)")
    plt.title("2D Density: True vs Predicted")
    plt.grid(True, alpha=0.3)
    
    # 2. 等高线图
    plt.subplot(2, 3, 2)
    # 创建网格
    x_min, x_max = y_true_denorm.min(), y_true_denorm.max()
    y_min, y_max = y_pred_denorm.min(), y_pred_denorm.max()
    xx, yy = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
    
    # 计算2D密度
    positions = np.vstack([xx.ravel(), yy.ravel()])
    values = np.vstack([y_true_denorm, y_pred_denorm])
    kernel = gaussian_kde(values)
    f = np.reshape(kernel(positions).T, xx.shape)
    
    plt.contourf(xx, yy, f, levels=20, cmap='Blues', alpha=0.8)
    plt.plot([x_min, x_max], [x_min, x_max], 'r--', lw=2)
    plt.xlabel("True Energy (GeV)")
    plt.ylabel("Predicted Energy (GeV)")
    plt.title("Contour Plot: Density Distribution")
    plt.colorbar(label='Density')
    plt.grid(True, alpha=0.3)
    
    # 3. 分箱散点图
    plt.subplot(2, 3, 3)
    # 创建分箱
    n_bins = 20
    x_bins = np.linspace(y_true_denorm.min(), y_true_denorm.max(), n_bins+1)
    y_bins = np.linspace(y_pred_denorm.min(), y_pred_denorm.max(), n_bins+1)
    
    # 计算每个箱中的点数
    H, xedges, yedges = np.histogram2d(y_true_denorm, y_pred_denorm, bins=[x_bins, y_bins])
    X, Y = np.meshgrid(xedges[:-1], yedges[:-1])
    
    # 绘制热图
    plt.pcolormesh(X, Y, H.T, cmap='hot', alpha=0.8)
    plt.plot([y_true_denorm.min(), y_true_denorm.max()], 
             [y_true_denorm.min(), y_true_denorm.max()], 'r--', lw=2)
    plt.colorbar(label='Count per Bin')
    plt.xlabel("True Energy (GeV)")
    plt.ylabel("Predicted Energy (GeV)")
    plt.title("Binned Scatter Plot")
    plt.grid(True, alpha=0.3)
    
    # 4. 残差vs真实值
    residuals = y_pred_denorm - y_true_denorm
    plt.subplot(2, 3, 4)
    plt.hexbin(y_true_denorm, residuals, gridsize=50, cmap='RdBu_r', alpha=0.8)
    plt.axhline(0, color='black', linestyle='--', lw=2)
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (GeV)")
    plt.ylabel("Residuals (Pred - True)")
    plt.title("Residuals vs True Energy")
    plt.grid(True, alpha=0.3)
    
    # 5. 相对误差分布
    relative_error = (y_pred_denorm - y_true_denorm) / y_true_denorm * 100
    plt.subplot(2, 3, 5)
    plt.hist(relative_error, bins=50, alpha=0.7, color='green', edgecolor='black')
    plt.axvline(0, color='red', linestyle='--', lw=2)
    plt.xlabel("Relative Error (%)")
    plt.ylabel("Counts")
    plt.title("Relative Error Distribution")
    plt.grid(True, alpha=0.3)
    
    # 6. 能量范围分布
    plt.subplot(2, 3, 6)
    plt.hist(y_true_denorm, bins=50, alpha=0.6, label='True Energy', color='blue', density=True)
    plt.hist(y_pred_denorm, bins=50, alpha=0.6, label='Predicted Energy', color='red', density=True)
    plt.xlabel("Energy (GeV)")
    plt.ylabel("Density")
    plt.title("Energy Distribution Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'./output_{model_name}/density_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='基于PT文件的MLP训练脚本')
    parser.add_argument('--data_file', type=str, default='./mlp.pt', help='PT文件路径')
    parser.add_argument('--batch_size', type=int, default=256, help='批大小')
    parser.add_argument('--epochs', type=int, default=200, help='训练轮数')
    parser.add_argument('--model_name', type=str, default='pt_mlp', help='模型名称')
    parser.add_argument('--hidden_sizes', type=int, nargs='+', default=[256, 128, 64], 
                       help='隐藏层大小（默认3层：256->128->64）')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout率')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器工作进程数')
    parser.add_argument('--resume', type=str, default='./output_pt_mlp/best_model.pth', 
                       help='best_model.pth文件路径（用于从训练好的模型权重继续训练，只加载权重，训练状态重新初始化）')
    
    # 优化器超参数
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='权重衰减')
    
    # 损失函数超参数
    parser.add_argument('--rel_error_epsilon', type=float, default=0.001, help='相对误差损失的epsilon参数（防止除零）')
    
    # 学习率调度器超参数
    parser.add_argument('--scheduler', type=str, default='plateau', 
                       choices=['plateau', 'cosine', 'step', 'exponential'],
                       help='学习率调度器类型: plateau(ReduceLROnPlateau), cosine(CosineAnnealingLR), step(StepLR), exponential(ExponentialLR)')
    parser.add_argument('--scheduler_factor', type=float, default=0.5, help='学习率调度器的衰减因子（plateau/step/exponential使用）')
    parser.add_argument('--scheduler_patience', type=int, default=5, help='学习率调度器的patience（plateau使用）')
    parser.add_argument('--scheduler_min_lr', type=float, default=1e-7, help='学习率调度器的最小学习率（plateau使用）')
    parser.add_argument('--scheduler_T_max', type=int, default=200, help='CosineAnnealingLR的T_max参数（最大epoch数）')
    parser.add_argument('--scheduler_step_size', type=int, default=30, help='StepLR的step_size参数（每多少个epoch衰减一次）')
    parser.add_argument('--scheduler_gamma', type=float, default=0.1, help='StepLR/ExponentialLR的gamma参数（衰减率）')
    
    # 早停超参数
    parser.add_argument('--early_stop_patience', type=int, default=20, help='早停的patience（多少个epoch无改善后停止）')
    
    args = parser.parse_args()
    
    # 参数验证
    if args.lr <= 0:
        raise ValueError("学习率必须大于0")
    if args.weight_decay < 0:
        raise ValueError("权重衰减不能为负数")
    if args.rel_error_epsilon <= 0:
        raise ValueError("相对误差epsilon必须大于0")
    if args.scheduler_factor <= 0 or args.scheduler_factor >= 1:
        raise ValueError("学习率调度器factor必须在(0, 1)之间")
    if args.scheduler_patience <= 0:
        raise ValueError("学习率调度器patience必须大于0")
    if args.scheduler_min_lr < 0:
        raise ValueError("学习率调度器min_lr不能为负数")
    if args.early_stop_patience <= 0:
        raise ValueError("早停patience必须大于0")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 使用设备: {device}")
    
    # 检查数据文件
    if not os.path.exists(args.data_file):
        print(f"❌ 数据文件不存在: {args.data_file}")
        return
    
    # 创建数据加载器
    print("📊 创建数据加载器...")
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_file, 
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # 获取原始范围信息用于反归一化
    print("📊 获取原始范围信息...")
    data = torch.load(args.data_file, map_location='cpu')
    original_ranges = data.get('original_ranges', {})
    if original_ranges:
        print(f"✅ 找到原始范围信息: {original_ranges}")
    else:
        print("⚠️  未找到原始范围信息，将使用默认范围")
    
    # 创建模型
    print(f"🏗️  创建MLP模型...")
    # 自动检测输入维度（根据数据是否有sumE）
    if 'sumE' in data:
        input_size = 121  # E(40) + N(40) + EoN(40) + sumE(1) = 121
        print(f"✅ 检测到sumE字段，使用输入维度: {input_size}")
    else:
        input_size = 120  # E(40) + N(40) + EoN(40) = 120
        print(f"⚠️  未检测到sumE字段，使用输入维度: {input_size}")
    
    model = SimpleMLP(
        input_size=input_size, 
        hidden_sizes=args.hidden_sizes, 
        dropout=args.dropout
    )
    model = model.to(device)
    
    print(f"模型结构:")
    print(model)
    
    # 训练模型
    print(f"🚀 开始训练...")
    train_losses, val_losses = train_model(
        train_loader, val_loader, model, device,
        num_epochs=args.epochs, model_name=args.model_name, resume_from=args.resume,
        lr=args.lr, weight_decay=args.weight_decay,
        rel_error_epsilon=args.rel_error_epsilon,
        scheduler_type=args.scheduler, scheduler_factor=args.scheduler_factor, 
        scheduler_patience=args.scheduler_patience, scheduler_min_lr=args.scheduler_min_lr,
        scheduler_T_max=args.scheduler_T_max, scheduler_step_size=args.scheduler_step_size,
        scheduler_gamma=args.scheduler_gamma, early_stop_patience=args.early_stop_patience
    )
    
    # 加载最佳模型并评估
    print(f"🔍 加载最佳模型进行评估...")
    model.load_state_dict(torch.load(f'./output_{args.model_name}/best_model.pth'))
    
    # 评估模型
    metrics = evaluate_model(model, test_loader, device, args.model_name, original_ranges)
    
    print(f"\n🎉 训练完成!")
    print(f"最佳验证损失: {min(val_losses):.6f}")
    print(f"最终测试R²: {metrics['r2_denorm']:.4f}")
    print(f"模型已保存到: ./output_{args.model_name}/")

if __name__ == "__main__":
    main()
