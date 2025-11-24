#!/usr/bin/env python
# coding: utf-8
"""
1D CNN training script, use 1dcnn.pt as input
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
import glob
import argparse
from tqdm import tqdm

class CNN1D_dataset(Dataset):
    def __init__(self, voxels, targets):
        self.voxels = voxels
        self.targets = targets
    
    def __len__(self):
        return len(self.voxels)
    
    def __getitem__(self, idx):
        return self.voxels[idx], self.targets[idx]


class ResidualBlock1D(nn.Module):
    """1D ResNet残差块 - 参考MXNet ResNet结构"""
    def __init__(self, in_channels, out_channels, stride=1, bottleneck=False):
        super(ResidualBlock1D, self).__init__()
        self.bottleneck = bottleneck
        self.stride = stride
        self.dim_match = (in_channels == out_channels) and (stride == 1)
        
        if bottleneck:
            # Bottleneck结构: 1x1 -> 3x1 -> 1x1
            mid_channels = int(out_channels * 0.25)
            self.bn1 = nn.BatchNorm1d(in_channels)
            self.conv1 = nn.Conv1d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn2 = nn.BatchNorm1d(mid_channels)
            self.conv2 = nn.Conv1d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn3 = nn.BatchNorm1d(mid_channels)
            self.conv3 = nn.Conv1d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
            
            if not self.dim_match:
                self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        else:
            # 基本结构: 3x1 -> 3x1
            self.bn1 = nn.BatchNorm1d(in_channels)
            self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn2 = nn.BatchNorm1d(out_channels)
            self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
            
            if not self.dim_match:
                self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        if self.bottleneck:
            out = self.bn1(x)
            out = self.relu(out)
            out = self.conv1(out)
            
            out = self.bn2(out)
            out = self.relu(out)
            out = self.conv2(out)
            
            out = self.bn3(out)
            out = self.relu(out)
            out = self.conv3(out)
            
            if self.dim_match:
                shortcut = x
            else:
                shortcut = self.shortcut(self.relu(self.bn1(x)))
        else:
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


class ResNet1D(nn.Module):
    """1D ResNet主干网络 - 参考MXNet ResNet结构"""
    def __init__(self, input_channels=1, filter_list=[64, 64, 64, 128], units=[2, 2, 2], bottleneck=False):
        super(ResNet1D, self).__init__()
        self.filter_list = filter_list
        self.units = units
        self.bottleneck = bottleneck
        
        # 初始BatchNorm和卷积层
        self.bn_data = nn.BatchNorm1d(input_channels)
        self.conv0 = nn.Conv1d(input_channels, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        
        # 构建ResNet stages
        self.stages = nn.ModuleList()
        for i in range(len(units)):
            stage = nn.ModuleList()
            # 第一个unit，stride可能为2（下采样）
            stride = 1 if i == 0 else 2
            stage.append(ResidualBlock1D(
                filter_list[i], 
                filter_list[i+1], 
                stride=stride, 
                bottleneck=bottleneck
            ))
            # 剩余的units，stride=1
            for j in range(units[i] - 1):
                stage.append(ResidualBlock1D(
                    filter_list[i+1], 
                    filter_list[i+1], 
                    stride=1, 
                    bottleneck=bottleneck
                ))
            self.stages.append(stage)
        
        # 最后的BatchNorm和激活
        self.bn1 = nn.BatchNorm1d(filter_list[-1])
        self.relu = nn.ReLU(inplace=True)
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)
    
    def forward(self, x):
        # 输入: (batch, channels, length)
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
        x = self.global_pool(x)  # (batch, channels, 1)
        x = x.view(x.size(0), -1)  # (batch, channels)
        return x


def FC(in_features, out_features, dropout_p=None, name=''):
    """全连接层辅助函数 - 参考MXNet FC函数"""
    layers = []
    layers.append(nn.Linear(in_features, out_features))
    layers.append(nn.ReLU(inplace=True))
    if dropout_p is not None and dropout_p > 0:
        layers.append(nn.Dropout(dropout_p))
    return nn.Sequential(*layers)


class CNN1D(nn.Module):
    """基于ResNet的1D CNN模型 - 参考MXNet ResNet结构"""
    def __init__(self, input_dim=120, dropout_p=0.3):
        super(CNN1D, self).__init__()
        # 输入: (batch, 120) -> (batch, 1, 120)
        
        # ResNet主干网络 - 参考get_subnet的参数
        # filter_list=[64, 64, 64, 128], units=[2, 2, 2], bottleneck=False
        self.backbone = ResNet1D(
            input_channels=1,
            filter_list=[64, 64, 64, 128],
            units=[2, 2, 2],
            bottleneck=False
        )
        
        # 全连接层 - 参考MXNet的FC结构
        # concat后接FC(512, dropout=0.3) -> FC_out(num_classes)
        fc_input_dim = 128  # ResNet输出的特征维度
        
        self.fc1 = FC(fc_input_dim, 512, dropout_p=dropout_p, name='fc1')
        self.fc_out = nn.Linear(512, 1)  # 回归任务，输出1维
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 输入 x 形状: (batch, 120) -> 转换为 (batch, 1, 120) 供 Conv1d 使用
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 120) -> (batch, 1, 120)
        
        # ResNet主干网络
        x = self.backbone(x)  # (batch, 128)
        
        # 全连接层
        x = self.fc1(x)  # (batch, 512)
        x = self.fc_out(x)  # (batch, 1)
        
        return x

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
    
def denormalize_energy(E_norm):
    """能量反归一化 - 从0-1范围恢复到1000-120000范围"""
    return E_norm * (120000.0 - 1000.0) + 1000.0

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
        # 兼容旧版本PyTorch：尝试使用weights_only参数，如果失败则回退
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            # 旧版本PyTorch不支持weights_only参数
            checkpoint = torch.load(model_path, map_location=device)
        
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

def train_model(model, train_loader, val_loader, device, num_epochs=100, output_dir="./output",
                lr=0.001, rel_error_epsilon=0.01, scheduler_type='cosine',
                scheduler_eta_min=0.0001, scheduler_factor=0.5, scheduler_patience=10,
                scheduler_step_size=30, scheduler_gamma=0.1,
                early_stop_patience=20, grad_clip_max_norm=1.0, resume_from=None):
    """训练模型
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 设备
        num_epochs: 训练轮数
        output_dir: 输出目录
        lr: 学习率
        rel_error_epsilon: 相对误差损失的epsilon参数
        scheduler_type: 学习率调度器类型，可选: 'cosine', 'plateau', 'step', 'exponential', 'none'
        scheduler_eta_min: 学习率调度器的最小学习率（cosine使用）
        scheduler_factor: 学习率调度器的衰减因子（plateau和exponential使用）
        scheduler_patience: 学习率调度器的patience（plateau使用）
        scheduler_step_size: 学习率调度器的步长（step使用）
        scheduler_gamma: 学习率调度器的gamma（step和exponential使用）
        early_stop_patience: 早停的patience
        grad_clip_max_norm: 梯度裁剪的最大范数
        resume_from: best_model.pth文件路径，如果提供则只加载模型权重继续训练
    """
    os.makedirs(output_dir, exist_ok=True)
    
    criterion = RelativeErrorLoss(epsilon=rel_error_epsilon)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 创建学习率调度器
    scheduler = None
    if scheduler_type.lower() == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=scheduler_eta_min)
    elif scheduler_type.lower() == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=scheduler_factor, patience=scheduler_patience, 
            min_lr=scheduler_eta_min, verbose=True
        )
    elif scheduler_type.lower() == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma)
    elif scheduler_type.lower() == 'exponential':
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)
    elif scheduler_type.lower() == 'none':
        scheduler = None
    else:
        print(f"⚠️  未知的scheduler类型: {scheduler_type}，将不使用scheduler")
        scheduler = None
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience = early_stop_patience
    patience_counter = 0
    
    # 如果提供了模型权重路径，尝试加载模型权重（不加载训练状态）
    if resume_from is not None:
        loaded = load_model_weights(resume_from, model, device)
        if loaded:
            print(f"📋 仅加载模型权重，训练状态将重新初始化")
    
    # 打印调度器信息
    if scheduler is not None:
        print(f"📊 使用学习率调度器: {scheduler_type}")
    else:
        print(f"📊 不使用学习率调度器（固定学习率: {lr}）")
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        train_preds = []
        train_targets = []
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for inputs, targets in train_pbar:
            inputs, targets = inputs.to(device).float(), targets.to(device).float()
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), targets.squeeze())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
            optimizer.step()
            
            epoch_train_loss += loss.item()
            train_pbar.set_postfix({'Train Loss': f'{loss.item():.6f}'})
            
            # 收集预测值和真实值
            train_preds.append(outputs.detach().cpu().numpy())
            train_targets.append(targets.detach().cpu().numpy())
        
        # 验证阶段
        model.eval()
        epoch_val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for inputs, targets in val_pbar:
                inputs, targets = inputs.to(device).float(), targets.to(device).float()
                outputs = model(inputs)
                loss = criterion(outputs.squeeze(), targets.squeeze())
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
        train_preds_all = np.concatenate(train_preds, axis=0).flatten()
        train_targets_all = np.concatenate(train_targets, axis=0).flatten()
        train_r2 = r2_score(train_targets_all, train_preds_all)
        
        val_preds_all = np.concatenate(val_preds, axis=0).flatten()
        val_targets_all = np.concatenate(val_targets, axis=0).flatten()
        val_r2 = r2_score(val_targets_all, val_preds_all)
        
        # 学习率调度
        if scheduler is not None:
            if scheduler_type.lower() == 'plateau':
                scheduler.step(avg_val_loss)  # ReduceLROnPlateau需要验证损失
            else:
                scheduler.step()  # 其他调度器不需要参数
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
            print(f"✅ 新最佳模型已保存 (Val Loss: {avg_val_loss:.6f})")
        else:
            patience_counter += 1
        
        # 打印进度
        current_lr = optimizer.param_groups[0]['lr']
        elapsed_time = time.time() - start_time
        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {avg_train_loss:.6f}, "
              f"Val Loss: {avg_val_loss:.6f}, Train R²: {train_r2:.6f}, Val R²: {val_r2:.6f}, "
              f"LR: {current_lr:.6f}, Time: {elapsed_time:.1f}s")
        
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

def plot_density_analysis(y_true, y_pred, y_true_denorm, y_pred_denorm, output_dir):
    """绘制密度分析图"""
    from scipy.stats import gaussian_kde
    
    print(f"📊 处理数据点: {len(y_true)} 个")
    
    # 1. 主要评估结果图
    plt.figure(figsize=(18, 6))
    
    # 归一化结果 - 使用hexbin显示密度
    plt.subplot(1, 3, 1)
    plt.hexbin(y_true, y_pred, gridsize=50, cmap='Blues', alpha=0.8)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (Normalized)")
    plt.ylabel("Predicted Energy (Normalized)")
    plt.title("1DCNN: Prediction vs Truth (Density)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 反归一化结果 - 使用hexbin显示密度
    plt.subplot(1, 3, 2)
    plt.hexbin(y_true_denorm, y_pred_denorm, gridsize=50, cmap='Reds', alpha=0.8)
    plt.plot([y_true_denorm.min(), y_true_denorm.max()], 
             [y_true_denorm.min(), y_true_denorm.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (MeV)")
    plt.ylabel("Predicted Energy (MeV)")
    plt.title("1DCNN: Prediction vs Truth (MeV, Density)")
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
    plt.title("1DCNN: Residual Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'evaluation_results.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 详细密度分析图
    plt.figure(figsize=(15, 10))
    
    # 1. 2D密度图
    plt.subplot(2, 3, 1)
    plt.hexbin(y_true_denorm, y_pred_denorm, gridsize=60, cmap='viridis', alpha=0.8)
    plt.plot([y_true_denorm.min(), y_true_denorm.max()], 
             [y_true_denorm.min(), y_true_denorm.max()], 'r--', lw=2)
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (MeV)")
    plt.ylabel("Predicted Energy (MeV)")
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
    plt.xlabel("True Energy (MeV)")
    plt.ylabel("Predicted Energy (MeV)")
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
    plt.xlabel("True Energy (MeV)")
    plt.ylabel("Predicted Energy (MeV)")
    plt.title("Binned Scatter Plot")
    plt.grid(True, alpha=0.3)
    
    # 4. 残差vs真实值
    residuals = y_pred_denorm - y_true_denorm
    plt.subplot(2, 3, 4)
    plt.hexbin(y_true_denorm, residuals, gridsize=50, cmap='RdBu_r', alpha=0.8)
    plt.axhline(0, color='black', linestyle='--', lw=2)
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (MeV)")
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
    plt.xlabel("Energy (MeV)")
    plt.ylabel("Density")
    plt.title("Energy Distribution Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'density_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()

def evaluate_model(model, test_loader, device, output_dir="./output"):
    """评估模型"""
    model.eval()
    y_true = []
    y_pred = []
    
    print("🔍 评估模型...")
    criterion = RelativeErrorLoss(epsilon=0.01)
    
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Evaluating")
        for inputs, targets in test_pbar:
            inputs, targets = inputs.to(device).float(), targets.to(device).float()
            outputs = model(inputs)
            
            # 确保数据被正确展平为1D数组
            targets_np = targets.cpu().numpy().flatten()
            outputs_np = outputs.cpu().numpy().flatten()
            
            y_true.extend(targets_np)
            y_pred.extend(outputs_np)
    
    # 转换为numpy数组并确保是1D
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # 反归一化
    y_true_denorm = denormalize_energy(y_true)
    y_pred_denorm = denormalize_energy(y_pred)
    
    # 计算归一化后的指标
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # 计算反归一化后的指标
    mse_denorm = mean_squared_error(y_true_denorm, y_pred_denorm)
    rmse_denorm = np.sqrt(mse_denorm)
    mae_denorm = mean_absolute_error(y_true_denorm, y_pred_denorm)
    r2_denorm = r2_score(y_true_denorm, y_pred_denorm)
    
    # 计算相对误差
    relative_error = np.abs((y_pred_denorm - y_true_denorm) / y_true_denorm)
    mean_relative_error = np.mean(relative_error)
    std_relative_error = np.std(relative_error)
    
    print("\n" + "="*60)
    print("📊 测试集评估结果 (归一化后)")
    print("="*60)
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")
    print(f"R²:   {r2:.6f}")
    
    print("\n" + "="*60)
    print("📊 测试集评估结果 (反归一化后 - MeV)")
    print("="*60)
    print(f"MSE:  {mse_denorm:.2f} MeV²")
    print(f"RMSE: {rmse_denorm:.2f} MeV")
    print(f"MAE:  {mae_denorm:.2f} MeV")
    print(f"R²:   {r2_denorm:.6f}")
    print(f"Mean Relative Error: {mean_relative_error:.4f} ({mean_relative_error*100:.2f}%)")
    print(f"Std Relative Error:  {std_relative_error:.4f} ({std_relative_error*100:.2f}%)")
    print("="*60)
    
    # 绘制预测vs真实值散点图
    plt.figure(figsize=(10, 8))
    plt.scatter(y_true_denorm, y_pred_denorm, alpha=0.5, s=1)
    plt.plot([y_true_denorm.min(), y_true_denorm.max()], 
             [y_true_denorm.min(), y_true_denorm.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('True Energy (MeV)', fontsize=12)
    plt.ylabel('Predicted Energy (MeV)', fontsize=12)
    plt.title(f'Prediction vs Truth (R² = {r2_denorm:.4f})', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'prediction_vs_truth.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 绘制残差图
    residuals = y_pred_denorm - y_true_denorm
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true_denorm, residuals, alpha=0.5, s=1)
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.xlabel('True Energy (MeV)', fontsize=12)
    plt.ylabel('Residual (Predicted - True) (MeV)', fontsize=12)
    plt.title('Residual Plot', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'residual_plot.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 绘制密度分析图
    plot_density_analysis(y_true, y_pred, y_true_denorm, y_pred_denorm, output_dir)
    
    return {
        'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2,
        'mse_denorm': mse_denorm, 'rmse_denorm': rmse_denorm, 
        'mae_denorm': mae_denorm, 'r2_denorm': r2_denorm,
        'mean_relative_error': mean_relative_error,
        'std_relative_error': std_relative_error
    }

def main():
    parser = argparse.ArgumentParser(description='1D CNN训练脚本')
    parser.add_argument('--data_file', type=str, default='1dcnn.pt', help='数据文件路径')
    parser.add_argument('--output_dir', type=str, default='./output_1dcnn', help='输出目录')
    parser.add_argument('--batch_size', type=int, default=128, help='批大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--train_ratio', type=float, default=0.7, help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='测试集比例')
    
    # 优化器超参数
    parser.add_argument('--lr', type=float, default=0.0001, help='学习率')
    
    # 损失函数超参数
    parser.add_argument('--rel_error_epsilon', type=float, default=0.001, help='相对误差损失的epsilon参数（防止除零）')
    
    # 学习率调度器超参数
    parser.add_argument('--scheduler', type=str, default='plateau', 
                       choices=['cosine', 'plateau', 'step', 'exponential', 'none'],
                       help='学习率调度器类型（默认: cosine）。cosine=余弦退火，plateau=基于验证损失，step=固定步长，exponential=指数衰减，none=不使用调度器')
    parser.add_argument('--scheduler_eta_min', type=float, default=1e-7, help='学习率调度器的最小学习率（cosine和plateau使用）')
    parser.add_argument('--scheduler_factor', type=float, default=0.5, help='学习率调度器的衰减因子（plateau和exponential使用）')
    parser.add_argument('--scheduler_patience', type=int, default=5, help='学习率调度器的patience（plateau使用）')
    parser.add_argument('--scheduler_step_size', type=int, default=30, help='学习率调度器的步长（step使用）')
    parser.add_argument('--scheduler_gamma', type=float, default=0.1, help='学习率调度器的gamma（step和exponential使用）')
    
    # 训练超参数
    parser.add_argument('--early_stop_patience', type=int, default=20, help='早停的patience（多少个epoch无改善后停止）')
    parser.add_argument('--grad_clip_max_norm', type=float, default=1.0, help='梯度裁剪的最大范数')
    parser.add_argument('--resume', type=str, default='output_1dcnn/best_model.pth', 
                       help='best_model.pth文件路径（用于从训练好的模型权重继续训练，只加载权重，训练状态重新初始化）')
    
    args = parser.parse_args()
    
    # 参数验证
    if args.lr <= 0:
        raise ValueError("学习率必须大于0")
    if args.rel_error_epsilon <= 0:
        raise ValueError("相对误差epsilon必须大于0")
    if args.scheduler_eta_min < 0:
        raise ValueError("学习率调度器min_lr不能为负数")
    if args.scheduler_factor <= 0 or args.scheduler_factor >= 1:
        raise ValueError("学习率调度器factor必须在(0, 1)之间")
    if args.scheduler_patience <= 0:
        raise ValueError("学习率调度器patience必须大于0")
    if args.scheduler_step_size <= 0:
        raise ValueError("学习率调度器step_size必须大于0")
    if args.scheduler_gamma <= 0 or args.scheduler_gamma >= 1:
        raise ValueError("学习率调度器gamma必须在(0, 1)之间")
    if args.early_stop_patience <= 0:
        raise ValueError("早停patience必须大于0")
    if args.grad_clip_max_norm <= 0:
        raise ValueError("梯度裁剪max_norm必须大于0")
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        raise ValueError("训练集、验证集和测试集的比例之和必须等于1.0")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 创建输出目录
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建模型
    model = CNN1D()
    model.to(device)
    
    # 加载数据集
    if not os.path.exists(args.data_file):
        raise FileNotFoundError(f"数据文件不存在: {args.data_file}")
    
    print(f"📂 加载数据文件: {args.data_file}")
    try:
        data = torch.load(args.data_file, map_location='cpu')
    except Exception as e:
        raise RuntimeError(f"加载数据文件失败: {e}")
    
    # 验证数据格式
    if 'voxels' not in data or 'targets' not in data:
        raise ValueError(f"数据文件格式错误: 缺少 'voxels' 或 'targets' 键。文件包含的键: {list(data.keys())}")
    
    voxels = data['voxels']
    targets = data['targets']
    
    # 验证数据形状
    if not isinstance(voxels, torch.Tensor) and not isinstance(voxels, np.ndarray):
        raise TypeError(f"voxels 必须是 torch.Tensor 或 numpy.ndarray，当前类型: {type(voxels)}")
    if not isinstance(targets, torch.Tensor) and not isinstance(targets, np.ndarray):
        raise TypeError(f"targets 必须是 torch.Tensor 或 numpy.ndarray，当前类型: {type(targets)}")
    
    # 转换为torch.Tensor
    if isinstance(voxels, np.ndarray):
        voxels = torch.from_numpy(voxels).float()
    if isinstance(targets, np.ndarray):
        targets = torch.from_numpy(targets).float()
    
    # 确保targets是1D或2D (batch_size, 1)
    if targets.dim() == 1:
        targets = targets.unsqueeze(1)
    elif targets.dim() > 2:
        raise ValueError(f"targets 维度错误: 期望1D或2D，得到 {targets.dim()}D")
    
    # 验证数据长度匹配
    if len(voxels) != len(targets):
        raise ValueError(f"数据长度不匹配: voxels={len(voxels)}, targets={len(targets)}")
    
    # 打印数据信息
    print(f"✅ 数据加载成功:")
    print(f"   样本数量: {len(voxels)}")
    print(f"   Voxels形状: {voxels.shape}")
    print(f"   Targets形状: {targets.shape}")
    print(f"   Voxels范围: [{voxels.min():.4f}, {voxels.max():.4f}]")
    print(f"   Targets范围: [{targets.min():.4f}, {targets.max():.4f}]")
    
    # 检查数据是否已归一化（targets应该在0-1范围内）
    if targets.min() < -0.1 or targets.max() > 1.1:
        print(f"⚠️  警告: targets范围不在预期的归一化范围[0,1]内: [{targets.min():.4f}, {targets.max():.4f}]")
        print(f"   如果数据未归一化，请确保denormalize_energy函数使用正确的范围")
    
    dataset = CNN1D_dataset(voxels, targets)
    
    train_ratio, val_ratio, test_ratio = args.train_ratio, args.val_ratio, args.test_ratio
    train_len = int(train_ratio * len(dataset))
    val_len   = int(val_ratio   * len(dataset))
    test_len  = len(dataset) - train_len - val_len
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_len, val_len, test_len], 
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 训练模型
    train_losses, val_losses = train_model(
        model, train_loader, val_loader, device, 
        num_epochs=args.epochs, output_dir=output_dir,
        lr=args.lr, rel_error_epsilon=args.rel_error_epsilon,
        scheduler_type=args.scheduler,
        scheduler_eta_min=args.scheduler_eta_min,
        scheduler_factor=args.scheduler_factor,
        scheduler_patience=args.scheduler_patience,
        scheduler_step_size=args.scheduler_step_size,
        scheduler_gamma=args.scheduler_gamma,
        early_stop_patience=args.early_stop_patience,
        grad_clip_max_norm=args.grad_clip_max_norm,
        resume_from=args.resume
    )
    
    # 加载最佳模型进行评估
    print("\n" + "="*60)
    print("📥 加载最佳模型进行评估...")
    print("="*60)
    best_model_path = os.path.join(output_dir, "best_model.pth")
    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"最佳模型文件不存在: {best_model_path}")
    # 使用weights_only=True避免警告（因为我们只加载模型权重）
    try:
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    except TypeError:
        # 旧版本PyTorch不支持weights_only参数
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    
    # 评估模型
    metrics = evaluate_model(model, test_loader, device, output_dir=output_dir)
    
    print("\n✅ 所有任务完成!")
    
if __name__ == "__main__":
    main()