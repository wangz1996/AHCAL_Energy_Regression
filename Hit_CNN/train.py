#!/usr/bin/env python
# coding: utf-8
"""
多PT文件训练脚本：基于CNN文件夹的现有训练代码结构
支持直接读取多个pt文件进行CNN模型训练
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import os
import glob
import argparse
from tqdm import tqdm

def denormalize_energy(normalized_E):
    """反归一化能量"""
    return normalized_E * (120000.0 - 1000.0) + 1000.0

def normalize_energy_sum(sumE_MeV):
    """归一化能量总和到[0,1]范围 - 使用除以2200的方式归一化"""
    # 总能量归一化方式: sumE_MeV / 2200.0
    return sumE_MeV/2200.0

class RelativeErrorLoss(nn.Module):
    """相对误差损失函数 - 使用 (error/target)^2 形式
    针对归一化数据优化：使用更大的epsilon，并限制最大损失值避免梯度爆炸
    """
    def __init__(self, epsilon=0.01, max_loss=100.0):
        """
        Args:
            epsilon: 防止除零的常数，对于归一化数据使用0.01更合适
            max_loss: 最大损失值，用于clip避免梯度爆炸
        """
        super().__init__()
        self.epsilon = epsilon
        self.max_loss = max_loss
    
    def forward(self, pred, target):
        error = target - pred
        
        # 计算相对误差: (error / target)^2
        # 对于归一化数据，使用更大的epsilon避免小target值导致损失爆炸
        # 使用 target^2 + epsilon^2 的形式更稳定
        loss = error.pow(2) / (target.pow(2) + self.epsilon)
        
        return torch.mean(loss)

class MultiPTDataset(Dataset):
    """多PT文件数据集类 - 优化版本，只加载一次数据"""
    
    def __init__(self, pt_files, indices=None):
        """
        Args:
            pt_files: PT文件路径列表
            indices: 数据索引列表，用于数据分割
        """
        self.pt_files = pt_files
        self.data_cache = {}
        self.total_samples = 0
        self.file_ranges = []
        
        print(f"📁 加载 {len(pt_files)} 个PT文件...")
        
        # 加载所有文件并计算总样本数
        for i, pt_file in enumerate(pt_files):
            print(f"  加载文件 {i+1}/{len(pt_files)}: {os.path.basename(pt_file)}")
            
            try:
                data = torch.load(pt_file, map_location='cpu')
                self.data_cache[i] = {
                    'voxels': data['voxels'],
                    'targets': data['targets'],
                    'metadata': data.get('metadata', [])
                }
                
                file_samples = len(data['voxels'])
                self.file_ranges.append((self.total_samples, self.total_samples + file_samples))
                self.total_samples += file_samples
                
                print(f"    样本数: {file_samples:,}")
                
            except Exception as e:
                print(f"    ❌ 加载失败: {e}")
                continue
        
        print(f"✅ 总样本数: {self.total_samples:,}")
        
        # 设置索引
        if indices is not None:
            self.indices = indices
        else:
            self.indices = list(range(self.total_samples))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        
        # 找到对应的文件
        file_idx = 0
        for i, (start, end) in enumerate(self.file_ranges):
            if start <= real_idx < end:
                file_idx = i
                local_idx = real_idx - start
                break
        
        # 获取数据
        voxel = self.data_cache[file_idx]['voxels'][local_idx]  # 已经是 (1, 40, 18, 18) 格式
        target = self.data_cache[file_idx]['targets'][local_idx]
        
        return voxel, target


class HybridDataset(Dataset):
    """混合数据集：同时提供CNN体素数据和MLP特征"""
    
    def __init__(self, pt_files, augment=False):
        """
        Args:
            pt_files: PT文件路径列表
            augment: 是否启用数据增强
        """
        self.pt_files = pt_files
        self.voxels = []
        self.targets = []
        self.metadata = []
        self.augment = augment
        
        print(f"📁 加载 {len(pt_files)} 个PT文件...")
        
        # 加载所有文件并合并数据
        for i, pt_file in enumerate(pt_files):
            print(f"  加载文件 {i+1}/{len(pt_files)}: {os.path.basename(pt_file)}")
            
            try:
                data = torch.load(pt_file, map_location='cpu')
                
                # 直接合并数据
                self.voxels.append(data['voxels'])
                self.targets.append(data['targets'])
                self.metadata.extend(data.get('metadata', []))
                
                print(f"    样本数: {len(data['voxels']):,}")
                
            except Exception as e:
                print(f"    ❌ 加载失败: {e}")
                continue
        
        # 检查是否有有效数据
        if not self.voxels:
            raise ValueError("没有成功加载任何数据文件")
        
        # 合并所有数据
        print(f"🔄 合并数据...")
        self.voxels = torch.cat(self.voxels, dim=0)
        self.targets = torch.cat(self.targets, dim=0)
        
        print(f"✅ 总样本数: {len(self.voxels):,}")
        print(f"体素形状: {self.voxels.shape}")
        print(f"目标形状: {self.targets.shape}")
    
    def __len__(self):
        return len(self.voxels)
    
    def __getitem__(self, idx):
        voxel = self.voxels[idx]  # 已经是 (1, 40, 18, 18) 格式，已归一化到[0,1]
        
        # 计算归一化后的voxel总和（这是归一化后的能量总和）
        # 注意：voxel中的每个元素都是归一化的hit能量[0,1]
        # 所以sumE的范围是[0, N]，其中N是voxel中非零元素的数量
        # 为了与目标能量尺度一致，需要将sumE归一化到[0,1]范围
        
        # 方法1: 先反归一化voxel，求和，再归一化（推荐）
        # 反归一化voxel到原始hit能量范围 [0.50, 239.79] MeV
        voxel_denorm = voxel * (239.79 - 0.50) + 0.50
        # 计算总能量（MeV）
        sumE_MeV = torch.sum(voxel_denorm)
        # 归一化总能量到[0,1]范围（使用除以2200的方式归一化）
        sumE_norm = normalize_energy_sum(sumE_MeV.item())
        sumE = torch.tensor(sumE_norm, dtype=torch.float32).unsqueeze(0)  # (1,)
        
        target = self.targets[idx]
        
        return voxel, sumE, target

class ResidualBlock2D(nn.Module):
    """2D ResNet残差块 - 基本结构: 3x3 -> 3x3"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock2D, self).__init__()
        self.stride = stride
        self.dim_match = (in_channels == out_channels) and (stride == 1)
        
        # 基本结构: 3x3 -> 3x3
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        
        if not self.dim_match:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        
        if self.dim_match:
            shortcut = x
        else:
            shortcut = self.shortcut(self.relu(self.bn1(x)))
        
        out = out + shortcut
        return out


class ResNet2D(nn.Module):
    """2D ResNet主干网络 - 参考1DCNN的ResNet1D结构"""
    def __init__(self, input_channels=40, filter_list=[64, 64, 128], units=[2, 2]):
        super(ResNet2D, self).__init__()
        self.filter_list = filter_list
        self.units = units
        
        # 初始BatchNorm和卷积层
        self.bn_data = nn.BatchNorm2d(input_channels)
        self.conv0 = nn.Conv2d(input_channels, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        
        # 构建ResNet stages
        self.stages = nn.ModuleList()
        for i in range(len(units)):
            stage = nn.ModuleList()
            # 第一个unit，stride可能为2（下采样）
            stride = 1 if i == 0 else 2
            stage.append(ResidualBlock2D(
                filter_list[i], 
                filter_list[i+1], 
                stride=stride
            ))
            # 剩余的units，stride=1
            for j in range(units[i] - 1):
                stage.append(ResidualBlock2D(
                    filter_list[i+1], 
                    filter_list[i+1], 
                    stride=1
                ))
            self.stages.append(stage)
        
        # 最后的BatchNorm和激活
        self.bn1 = nn.BatchNorm2d(filter_list[-1])
        self.relu = nn.ReLU(inplace=True)
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)
    
    def forward(self, x):
        # 输入: (batch, channels, height, width)
        x = self.bn_data(x)
        x = self.conv0(x)
        
        # 通过各个stages
        for stage in self.stages:
            for unit in stage:
                x = unit(x)
        
        # 最后的BN和激活
        x = self.bn1(x)
        x = self.relu(x)
        # 全局平均池化
        x = self.global_pool(x)  # (batch, channels, 1, 1)
        x = x.view(x.size(0), -1)  # (batch, channels)
        return x


def FC(in_features, out_features, dropout_p=None, name=''):
    """全连接层辅助函数 - 参考1DCNN的FC函数"""
    layers = []
    layers.append(nn.Linear(in_features, out_features))
    layers.append(nn.ReLU(inplace=True))
    if dropout_p is not None and dropout_p > 0:
        layers.append(nn.Dropout(dropout_p))
    return nn.Sequential(*layers)


class HybridCNN(nn.Module):
    """混合CNN+能量总和模型：使用ResNet2D提取空间特征，能量总和拼接到最后全连接层"""
    
    def __init__(self, input_shape=(40, 18, 18), sumE_dim=1, dropout_p=0.3):
        """
        混合CNN+能量总和模型用于量能器能量回归
        输入形状: (depth, height, width) = (40, 18, 18)
        能量总和维度: 1 (40x18x18的能量总和)
        数据格式: (N, 40, 18, 18) - 40个channel的18x18图像
        """
        super(HybridCNN, self).__init__()
        
        self.input_shape = input_shape
        self.sumE_dim = sumE_dim  # (1,)
        
        # ResNet2D主干网络 - 简化版本以减少过拟合
        # 进一步减少层数: 只使用1个stage，通道数从64直接到128
        # filter_list=[64, 128], units=[1] - 只有1个stage，1个残差块
        self.backbone = ResNet2D(
            input_channels=40,
            filter_list=[64, 128],
            units=[1]
        )
        
        # 全连接层 - 减少FC层维度以降低模型复杂度
        # CNN特征(128) + 能量总和(1) = 129 -> FC(256, dropout=0.3) -> FC_out(1)
        fc_input_dim = 128  # ResNet输出的特征维度
        
        self.fc1 = FC(fc_input_dim + sumE_dim, 256, dropout_p=dropout_p, name='fc1')  # 从512减少到256
        self.fc_out = nn.Linear(256, 1)  # 回归任务，输出1维
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重 - 参考1DCNN的初始化方法"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, sumE):
        """
        Args:
            x: CNN输入 (B, 40, 18, 18)
            sumE: 能量总和 (B, 1) - 必需
        """
        # 数据格式处理：输入应该是 (B, 40, 18, 18)
        if x.dim() == 5:  # (B, 1, 40, 18, 18) -> (B, 40, 18, 18)
            x = x.squeeze(1)
        elif x.dim() == 4:  # (B, 40, 18, 18) 已经是正确格式
            pass
        else:
            raise ValueError(f"Unexpected input dimension: {x.dim()}, expected 4 or 5")
        
        # ResNet2D主干网络提取特征
        cnn_features = self.backbone(x)  # (B, 128)
        
        # 确保sumE是 (B, 1) 形状
        if sumE.dim() == 1:
            # 如果是 (B,) 形状，需要unsqueeze
            sumE = sumE.unsqueeze(1)  # (B,) -> (B, 1)
        elif sumE.dim() == 0:
            # 如果是标量（不应该发生），需要reshape
            sumE = sumE.view(1, 1)  # () -> (1, 1)
        
        # 拼接CNN和能量总和特征
        combined_features = torch.cat([cnn_features, sumE], dim=1)  # (B, 129)
        
        # 全连接层: 129 -> 256 -> 1
        x = self.fc1(combined_features)  # (B, 256)
        x = self.fc_out(x)  # (B, 1)
        
        return x.view(-1)


def find_pt_files(directory, pattern):
    """查找PT文件"""
    search_pattern = os.path.join(directory, pattern)
    files = glob.glob(search_pattern)
    return sorted(files)

def create_dataloaders(pt_files, train_ratio=0.7, val_ratio=0.15, batch_size=256, num_workers=4, augment=False):
    """创建数据加载器 - 仅支持混合CNN+能量总和模型"""
    
    # 创建混合数据集（CNN + MLP特征）
    print(f"🔄 创建混合数据集 (CNN + 能量总和)...")
    combined_dataset = HybridDataset(pt_files, augment=augment)
    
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

def train_model(train_loader, val_loader, model, device, num_epochs=150, model_name="multi_pt", 
                learning_rate=0.001, weight_decay=5e-4,
                epsilon=0.01, max_loss=100.0,
                scheduler_type='cosine', T_max=None, eta_min=1e-7,
                plateau_factor=0.5, plateau_patience=3, grad_clip=1.0):
    """训练模型"""
    
    # 创建输出目录
    output_dir = f"./output_{model_name}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 损失函数：使用相对误差损失（针对归一化数据优化）
    criterion = RelativeErrorLoss(epsilon=epsilon, max_loss=max_loss)
    loss_name = "RelativeErrorLoss (相对平方误差: (error/target)^2)"
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)  # 使用AdamW
    
    # 学习率调度器：根据类型选择
    if scheduler_type == 'cosine':
        # 余弦退火调度器
        if T_max is None:
            T_max = num_epochs  # 默认使用总epoch数
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min
        )
    elif scheduler_type == 'plateau':
        # ReduceLROnPlateau调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=plateau_factor, 
            patience=plateau_patience, verbose=True, min_lr=eta_min
        )
    else:
        raise ValueError(f"不支持的调度器类型: {scheduler_type}，支持的类型: 'cosine', 'plateau'")
    
    # 训练记录
    train_losses = []
    val_losses = []
    
    print(f"🚀 开始训练模型...")
    print(f"设备: {device}")
    print(f"模型类型: 混合CNN+MLP")
    print(f"模型参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"训练样本: {len(train_loader.dataset):,}")
    print(f"验证样本: {len(val_loader.dataset):,}")
    print(f"损失函数: {loss_name}")
    
    start_time = time.time()
    best_val_loss = float('inf')
    patience = 20  # 进一步减少patience，更早停止（防止过拟合）
    patience_counter = 0
    min_delta = 1e-4  # 提高最小改善阈值，需要更明显的改善才保存模型
    
    # 训练循环
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        
        # 用于计算训练集指标（只在特定epoch计算以节省时间）
        compute_train_metrics = (epoch == num_epochs - 1) or ((epoch + 1) % 10 == 0)
        train_preds = []
        train_targets = []
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for i, batch_data in enumerate(train_pbar):
            # 混合模型：输入 (voxels, sumE, targets) - sumE是能量总和
            inputs, sumE, targets = batch_data
            inputs, sumE, targets = inputs.to(device).float(), sumE.to(device).float(), targets.to(device).float()
            outputs = model(inputs, sumE)
            loss = criterion(outputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪 - 使用更保守的裁剪以稳定训练
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            
            optimizer.step()
            
            epoch_train_loss += loss.item()
            train_pbar.set_postfix({'Loss': f'{loss.item():.6f}'})
            
            # 收集预测值和真实值用于计算指标
            if compute_train_metrics:
                train_preds.append(outputs.detach().cpu().numpy())
                train_targets.append(targets.detach().cpu().numpy())
        
        # 验证阶段
        model.eval()
        epoch_val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for batch_data in val_pbar:
                # 混合模型：输入 (voxels, sumE, targets) - sumE是能量总和
                inputs, sumE, targets = batch_data
                inputs, sumE, targets = inputs.to(device).float(), sumE.to(device).float(), targets.to(device).float()
                outputs = model(inputs, sumE)
                loss = criterion(outputs, targets)
                epoch_val_loss += loss.item()
                val_pbar.set_postfix({'Val Loss': f'{loss.item():.6f}'})
                
                # 收集预测值和真实值
                val_preds.append(outputs.cpu().numpy())
                val_targets.append(targets.cpu().numpy())
        
        # 计算平均损失
        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        # 计算指标
        train_metrics = {}
        if compute_train_metrics and len(train_preds) > 0:
            train_preds_all = np.concatenate(train_preds, axis=0).flatten()
            train_targets_all = np.concatenate(train_targets, axis=0).flatten()
            train_metrics['mae'] = mean_absolute_error(train_targets_all, train_preds_all)
            train_metrics['rmse'] = np.sqrt(mean_squared_error(train_targets_all, train_preds_all))
            train_metrics['r2'] = r2_score(train_targets_all, train_preds_all)
        
        val_preds_all = np.concatenate(val_preds, axis=0).flatten()
        val_targets_all = np.concatenate(val_targets, axis=0).flatten()
        val_metrics = {
            'mae': mean_absolute_error(val_targets_all, val_preds_all),
            'rmse': np.sqrt(mean_squared_error(val_targets_all, val_preds_all)),
            'r2': r2_score(val_targets_all, val_preds_all)
        }
        
        # 学习率调度 - 根据调度器类型选择调用方式
        if scheduler_type == 'cosine':
            scheduler.step()  # 余弦退火：每个epoch自动调整
        elif scheduler_type == 'plateau':
            scheduler.step(avg_val_loss)  # Plateau：基于验证损失调整
        
        # 早停检查 - 改进版本
        improvement = best_val_loss - avg_val_loss
        if improvement > min_delta:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
            print(f"✅ 新最佳模型已保存 (Val Loss: {avg_val_loss:.6f}, 改善: {improvement:.6f})")
        else:
            patience_counter += 1
        
        # 打印当前epoch的损失和指标（每个epoch都打印）
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.6f}", end="")
        if train_metrics:
            print(f" | MAE: {train_metrics['mae']:.6f} | RMSE: {train_metrics['rmse']:.6f} | R²: {train_metrics['r2']:.6f}")
        else:
            print()
        
        print(f"                  Val Loss: {avg_val_loss:.6f} | MAE: {val_metrics['mae']:.6f} | RMSE: {val_metrics['rmse']:.6f} | R²: {val_metrics['r2']:.6f}")
        
        # 每5个epoch打印一次详细进度（包含学习率和时间）
        if (epoch + 1) % 5 == 0:
            elapsed_time = time.time() - start_time
            print(f"                  LR: {current_lr:.6f}, Time: {elapsed_time:.1f}s")
        
        # 早停
        if patience_counter >= patience:
            print(f"⏹️  早停于第 {epoch+1} 轮")
            break
    
    total_time = time.time() - start_time
    print(f"🎉 训练完成! 总时间: {total_time:.1f}秒")
    
    # 绘制loss曲线（使用对数y轴）
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.yscale('log')  # 使用对数y轴
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return train_losses, val_losses

def evaluate_model(model, test_loader, device, model_name="multi_pt"):
    """评估模型 - 仅支持混合CNN+MLP模型"""
    model.eval()
    y_true = []
    y_pred = []
    
    print("🔍 评估模型...")
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Evaluating")
        for batch_data in test_pbar:
            # 混合模型：输入 (voxels, sumE, targets) - sumE是能量总和
            inputs, sumE, targets = batch_data
            inputs, sumE, targets = inputs.to(device).float(), sumE.to(device).float(), targets.to(device).float()
            outputs = model(inputs, sumE).view(-1)
            
            y_true.extend(targets.cpu().numpy())
            y_pred.extend(outputs.cpu().numpy())
    
    # 转 numpy
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 反归一化
    y_true_denorm = denormalize_energy(y_true)
    y_pred_denorm = denormalize_energy(y_pred)
    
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
    
    # 创建密度分析图
    plot_density_analysis(y_true, y_pred, y_true_denorm, y_pred_denorm, model_name)
    
    return {
        'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2,
        'mse_denorm': mse_denorm, 'rmse_denorm': rmse_denorm, 
        'mae_denorm': mae_denorm, 'r2_denorm': r2_denorm
    }

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='多PT文件训练脚本')
    parser.add_argument('--data_dir', type=str, default='./', help='PT文件目录')
    parser.add_argument('--pattern', type=str, default='cnn_500k.pt', help='PT文件匹配模式')
    parser.add_argument('--batch_size', type=int, default=256, help='批大小 (减小以防止过拟合)')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='梯度裁剪阈值 (max_norm)')
    parser.add_argument('--epochs', type=int, default=200, help='训练轮数')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器工作进程数')
    parser.add_argument('--epsilon', type=float, default=0.001, help='相对误差损失的epsilon参数')
    parser.add_argument('--max_loss', type=float, default=100.0, help='相对误差损失的最大损失值（用于clip）')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='学习率 (进一步降低防止过拟合)')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='权重衰减 (增强正则化，从1e-4增加到5e-4)')
    parser.add_argument('--scheduler', type=str, default='plateau', choices=['cosine', 'plateau'], 
                        help='学习率调度器类型: cosine(余弦退火) 或 plateau(基于验证损失)')
    parser.add_argument('--scheduler_T_max', type=int, default=None, help='余弦退火调度器的T_max参数（周期数，默认等于总epoch数）')
    parser.add_argument('--scheduler_eta_min', type=float, default=1e-7, help='调度器的最小学习率（eta_min，两种调度器共用）')
    parser.add_argument('--plateau_factor', type=float, default=0.5, help='ReduceLROnPlateau的factor参数（学习率衰减因子）')
    parser.add_argument('--plateau_patience', type=int, default=3, help='ReduceLROnPlateau的patience参数（等待轮数）')
    parser.add_argument('--augment', action='store_true', help='启用数据增强 (会降低训练速度)')
    parser.add_argument('--load_model', type=str, default=None, help='从指定路径加载模型权重继续训练（例如: ./output_multi_pt_hybrid_cnn/best_model.pth）')
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 使用设备: {device}")
    
    # 查找PT文件
    print(f"🔍 搜索PT文件...")
    pt_files = find_pt_files(args.data_dir, args.pattern)
    
    if not pt_files:
        print(f"❌ 在目录 {args.data_dir} 中没有找到匹配 {args.pattern} 的文件")
        return
    
    print(f"✅ 找到 {len(pt_files)} 个PT文件:")
    for i, file in enumerate(pt_files, 1):
        print(f"  {i:2d}. {os.path.basename(file)}")
    
    # 创建数据加载器
    print(f"\n📊 创建数据加载器...")
    train_loader, val_loader, test_loader = create_dataloaders(
        pt_files, 
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=args.augment  # 使用命令行参数控制数据增强
    )
    
    # 创建HybridCNN模型
    print(f"🏗️  创建HybridCNN模型 (ResNet2D+能量总和混合结构)...")
    model = HybridCNN(input_shape=(40, 18, 18), sumE_dim=1, dropout_p=0.3)  # 使用dropout=0.3以改善过拟合
    model_name = "cnn"
    
    model = model.to(device)
    
    # 如果指定了模型路径，加载模型权重
    if args.load_model is not None:
        if not os.path.exists(args.load_model):
            raise FileNotFoundError(f"❌ 模型文件不存在: {args.load_model}")
        
        print(f"📦 从指定路径加载模型权重: {args.load_model}")
        try:
            # 尝试加载完整checkpoint（包含优化器和调度器状态）
            checkpoint = torch.load(args.load_model, map_location=device, weights_only=False)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # 完整checkpoint格式
                missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                print(f"✅ 模型权重已加载（从checkpoint格式）")
                if missing_keys:
                    print(f"   ⚠️  缺失的键: {len(missing_keys)} 个（可能是新添加的层）")
                if unexpected_keys:
                    print(f"   ⚠️  意外的键: {len(unexpected_keys)} 个（可能是已移除的层）")
                if 'epoch' in checkpoint:
                    print(f"   原训练进度: epoch {checkpoint['epoch']}")
                if 'best_val_loss' in checkpoint:
                    print(f"   原最佳验证损失: {checkpoint['best_val_loss']:.6f}")
            else:
                # 仅模型权重格式
                missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
                print(f"✅ 模型权重已加载（仅权重格式）")
                if missing_keys:
                    print(f"   ⚠️  缺失的键: {len(missing_keys)} 个（可能是新添加的层）")
                if unexpected_keys:
                    print(f"   ⚠️  意外的键: {len(unexpected_keys)} 个（可能是已移除的层）")
        except Exception as e:
            raise RuntimeError(f"❌ 加载模型失败: {e}")
    else:
        print(f"🆕 使用新初始化的模型")
    
    print(f"🎯 HybridCNN模型结构 (ResNet2D+能量总和混合结构 - 简化版):")
    print(f"  CNN输入: 40通道 18x18 图像")
    print(f"  能量总和输入: 1维特征 (40x18x18的能量总和)")
    print(f"  ResNet2D主干: filter_list=[64, 128], units=[1] - 已大幅简化")
    print(f"  残差块数: 1个 (Stage1:1个) - 进一步减少以降低模型复杂度")
    print(f"  卷积层: 初始Conv0 + 1个残差块内卷积")
    print(f"  BatchNorm: 每个残差块都有")
    print(f"  全局池化: AdaptiveAvgPool2d(1)")
    print(f"  激活函数: ReLU")
    print(f"  全连接层: 129→256→1 (CNN:128 + 能量总和:1) - FC层维度已减少")
    print(f"  Dropout: 0.3 (FC层，用于改善过拟合)")
    print(f"  权重初始化: Kaiming(Conv) + Xavier(FC)")
    print(f"  数据增强: {'启用' if args.augment else '禁用'} (随机噪声)")
    print(f"  优化器: AdamW (权重衰减{args.weight_decay})")
    if args.scheduler == 'cosine':
        T_max_display = args.scheduler_T_max if args.scheduler_T_max is not None else args.epochs
        print(f"  学习率调度: CosineAnnealingLR (T_max={T_max_display}, eta_min={args.scheduler_eta_min})")
    elif args.scheduler == 'plateau':
        print(f"  学习率调度: ReduceLROnPlateau (factor={args.plateau_factor}, patience={args.plateau_patience}, min_lr={args.scheduler_eta_min})")
    print(f"  归一化范围: 能量[1000-120000]MeV, 击中[0.50-239.79]MeV")
    print(f"  学习率: {args.learning_rate}")
    print(f"  权重衰减: {args.weight_decay} (已增强正则化)")
    print(f"  梯度裁剪: {args.grad_clip}")
    print(f"  批大小: {args.batch_size}")
    print(f"  训练轮数: {args.epochs}")
    if args.load_model is not None:
        print(f"  模型加载: 从 {args.load_model} 继续训练")
    else:
        print(f"  模型加载: 新初始化")
    print(f"  损失函数: RelativeErrorLoss (相对平方误差，针对归一化数据优化)")
    print(f"    Epsilon: {args.epsilon}, Max Loss: {args.max_loss}")
    
    print(f"模型结构:")
    print(model)
    
    # 训练模型（根据参数选择损失函数）
    print(f"🚀 开始训练...")
    train_losses, val_losses = train_model(
        train_loader, val_loader, model, device,
        num_epochs=args.epochs, model_name=model_name, 
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        epsilon=args.epsilon, max_loss=args.max_loss,
        scheduler_type=args.scheduler,
        T_max=args.scheduler_T_max, eta_min=args.scheduler_eta_min,
        plateau_factor=args.plateau_factor, plateau_patience=args.plateau_patience,
        grad_clip=args.grad_clip
    )
    
    # 加载最佳模型并评估
    print(f"🔍 加载最佳模型进行评估...")
    best_model_path = f'./output_{model_name}/best_model.pth'
    try:
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    except TypeError:
        # 旧版本PyTorch不支持weights_only参数
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    
    # 评估模型
    metrics = evaluate_model(model, test_loader, device, model_name)
    
    print(f"\n🎉 训练完成!")
    print(f"最佳验证损失: {min(val_losses):.6f}")
    print(f"最终测试R²: {metrics['r2_denorm']:.4f}")
    print(f"模型已保存到: ./output_{model_name}/")

def plot_density_analysis(y_true, y_pred, y_true_denorm, y_pred_denorm, model_name):
    """绘制密度分析图 - 替代散点图"""
    from scipy.stats import gaussian_kde
    
    # 创建输出目录
    os.makedirs(f'./output_{model_name}', exist_ok=True)
    
    # 1. 主要评估结果图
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
    
    # 残差分布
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
    
    # 2. 详细密度分析图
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

if __name__ == "__main__":
    main()
