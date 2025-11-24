#!/usr/bin/env python
# coding: utf-8
"""
量能器能量回归训练脚本 - 基于ParticleTransformer
"""

import os
import warnings

# 抑制所有警告
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# 抑制PyTorch警告
torch.set_warn_always(False)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import argparse
from tqdm import tqdm

# 尝试导入weaver，如果不存在则使用简化版本
try:
    from weaver.nn.model.ParticleTransformer import ParticleTransformer
    from weaver.utils.logger import _logger
    USE_WEAVER = True
except ImportError:
    USE_WEAVER = False


def normalize_target(E):
    """能量归一化 - 使用固定范围1000-120000进行0-1归一化"""
    # 使用固定归一化范围: 1000 - 120000 MeV
    return (E - 1000.0) / (120000.0 - 1000.0)

def denormalize_energy(normalized_E):
    """反归一化能量"""
    return normalized_E * (120000.0 - 1000.0) + 1000.0

def normalize_coordinate(coord, coord_type):
    """坐标归一化到[0,1]范围"""
    if coord_type == 'Z':
        # Z坐标范围: 0 到 1200 (40层 * 30mm)
        return coord / 1200.0
    else:
        return coord

def normalize_layer_e(E):
    """层能量归一化"""
    return E / 371.3

def normalize_layer_n(N):
    """层击中数归一化"""
    return N / 57.0

def normalize_layer_etn(R):
    """层E/N归一化"""
    return R / 100.0

def normalize_layer_energy(layer_energy):
    """每层能量归一化到[0,1]范围"""
    return normalize_layer_e(layer_energy)

def normalize_layer_hit_count(layer_hit_count):
    """每层击中数归一化到[0,1]范围"""
    return normalize_layer_n(layer_hit_count)

def normalize_e_over_n(e_over_n):
    """E/N（能量/击中数）归一化到[0,1]范围"""
    return normalize_layer_etn(e_over_n)


class RelativeErrorLoss(nn.Module):
    """相对平方误差损失函数 - 针对归一化数据优化"""
    
    def __init__(self, epsilon=0.01, max_loss=100.0):
        super().__init__()
        self.epsilon = epsilon
        self.max_loss = max_loss
    
    def forward(self, pred, target):
        error = target - pred
        # 对于归一化数据，使用更大的epsilon避免小target值导致损失爆炸
        target_safe_squared = target.pow(2) + self.epsilon ** 2
        relative_error_squared = error.pow(2) / target_safe_squared
        # Clip损失值避免极端情况导致梯度爆炸
        relative_error_squared = torch.clamp(relative_error_squared, max=self.max_loss)
        return torch.mean(relative_error_squared)


class MSELoss(nn.Module):
    """MSE损失函数 - 作为备选"""
    
    def forward(self, pred, target):
        return torch.mean((pred - target) ** 2)


class CaloParTDataset(Dataset):
    """量能器ParticleTransformer数据集 - Layer Level版本
    
    每个事件包含40层，每层4个特征：
    - Z坐标（归一化）
    - 能量（归一化）
    - 击中数（归一化）
    - E/N（归一化）
    """
    
    def __init__(self, pt_file, indices=None):
        """
        Args:
            pt_file: PT文件路径（torch_geometric Data格式）
            indices: 数据索引列表，用于数据分割
        """
        self.pt_file = pt_file
        
        # 加载torch_geometric Data格式的数据
        data_list = torch.load(pt_file, map_location='cpu', weights_only=False)
        
        # 提取特征和目标
        self.layer_features = []  # List of (40, 4) tensors
        self.targets = []  # List of scalars
        
        for data in data_list:
            # data.x: (40, 4) - 40层，每层4个特征
            # data.y: scalar - 归一化的目标能量
            features = data.x.float()  # (40, 4)
            target = data.y.float()
            
            # 数据清理：替换NaN和Inf
            features = torch.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
            target = torch.nan_to_num(target, nan=0.0, posinf=1e6, neginf=-1e6)
            
            self.layer_features.append(features)
            self.targets.append(target)
        
        # 转换为tensor以便索引
        self.layer_features = torch.stack(self.layer_features)  # (N, 40, 4)
        self.targets = torch.stack(self.targets)  # (N,)
        
        # 设置索引
        if indices is not None:
            self.indices = indices
        else:
            self.indices = list(range(len(self.targets)))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        
        # layer_features: (40, 4) - 40层，每层4个特征 [Z, E, N, E/N]
        # 创建mask：所有层都是有效的（固定40层）
        features = self.layer_features[real_idx]  # (40, 4)
        
        # 确保features形状正确：移除多余的维度
        if features.dim() == 3:
            # 如果是 (40, 4, 1)，squeeze最后一个维度
            features = features.squeeze(-1)
        elif features.dim() != 2:
            # 其他情况，尝试reshape
            features = features.view(40, 4)
        
        # 最终检查：确保是 (40, 4)
        if features.shape != (40, 4):
            features = features.view(40, 4)
        
        mask = torch.ones(40, dtype=torch.float32)  # (40,) - 所有层都有效
        target = self.targets[real_idx]
        
        # 再次检查并清理NaN
        features = torch.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
        target = torch.nan_to_num(target, nan=0.0, posinf=1e6, neginf=-1e6)
        
        return features, mask, target


class SimpleCaloParT(nn.Module):
    """简化的量能器ParticleTransformer模型 - Layer Level版本
    
    输入特征维度：4（每层）
    - Z坐标（归一化）
    - 能量（归一化）
    - 击中数（归一化）
    - E/N（归一化）
    
    固定40层，每层4个特征
    """
    
    def __init__(self, input_dim=4, embed_dim=128, num_heads=8, num_layers=4, num_layers_fixed=40):
        super().__init__()
        
        self.num_layers_fixed = num_layers_fixed  # 固定40层
        
        # 输入投影（使用标准初始化）
        self.input_proj = nn.Linear(input_dim, embed_dim)
        nn.init.xavier_uniform_(self.input_proj.weight, gain=1.0)
        nn.init.zeros_(self.input_proj.bias)
        
        # Transformer编码器（降低dropout，增加稳定性）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.05,  # 降低dropout
            batch_first=True,
            norm_first=True  # 使用pre-norm，更稳定
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 全局池化 + 回归头（使用更保守的初始化）
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.BatchNorm1d(256),  # 添加BatchNorm
            nn.ReLU(),
            nn.Dropout(0.1),  # 降低dropout
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),  # 添加BatchNorm
            nn.ReLU(),
            nn.Dropout(0.1),  # 降低dropout
            nn.Linear(128, 1)
        )
        
        # 初始化FC层
        for m in self.fc:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
    
    def forward(self, features, mask):
        # features: (B, 40, 4) - 40层，每层4个特征
        # mask: (B, 40) - 所有层都有效（固定40层）
        
        # 检查输入形状并修复
        batch_size = mask.shape[0]
        
        if features.dim() == 2:
            # 如果 features 是 (B*40, 4)，需要 reshape 成 (B, 40, 4)
            features = features.view(batch_size, 40, 4)
        elif features.dim() == 3:
            # 确保形状正确 (B, 40, 4)
            if features.shape[1] != 40 or features.shape[2] != 4:
                features = features.view(batch_size, 40, 4)
        elif features.dim() == 4:
            # 如果 features 是 (B, 40, 4, 1)，需要 squeeze 最后一个维度
            if features.shape[-1] == 1:
                features = features.squeeze(-1)  # (B, 40, 4, 1) -> (B, 40, 4)
            else:
                # 其他4维情况，尝试reshape
                features = features.view(batch_size, 40, 4)
        else:
            raise ValueError(f"Unexpected features shape: {features.shape}, expected (B, 40, 4)")
        
        # 最终检查：确保形状正确
        if features.shape != (batch_size, 40, 4):
            features = features.view(batch_size, 40, 4)
        
        # 检查输入
        features = torch.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 投影到embedding空间
        x = self.input_proj(features)  # (B, 40, embed_dim)
        
        # 应用mask（将padding位置设为0，虽然所有层都有效）
        mask_expanded = mask.unsqueeze(-1)  # (B, 40, 1)
        x = x * mask_expanded
        
        # Transformer编码
        # 确保mask是bool类型（所有层都有效，所以padding_mask全为False）
        padding_mask = (1 - mask).bool()
        x = self.transformer(x, src_key_padding_mask=padding_mask)  # (B, 40, embed_dim)
        
        # 全局平均池化（所有层都有效，直接平均）
        x = x * mask_expanded
        mask_sum = mask.sum(dim=1, keepdim=True)
        mask_sum = torch.clamp(mask_sum, min=1.0)  # 确保至少为1，避免除零
        x = x.sum(dim=1) / mask_sum  # (B, embed_dim)
        
        # 检查中间结果
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 回归输出
        output = self.fc(x)  # (B, 1)
        output = output.squeeze(-1)  # (B,)
        
        # 限制输出范围在合理区间（归一化后的能量应该在[0,1]附近）
        output = torch.clamp(output, min=-1.0, max=2.0)
        
        # 最终检查
        output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)
        return output


def collate_fn(batch):
    """自定义collate函数，确保正确堆叠batch数据"""
    features_list, mask_list, target_list = zip(*batch)
    
    # 堆叠features: (B, 40, 4)
    features = torch.stack(features_list, dim=0)
    
    # 堆叠mask: (B, 40)
    mask = torch.stack(mask_list, dim=0)
    
    # 堆叠targets: (B,)
    targets = torch.stack(target_list, dim=0)
    
    return features, mask, targets


def create_dataloaders(pt_file, train_ratio=0.7, val_ratio=0.15, batch_size=32, num_workers=4):
    """创建数据加载器"""
    
    dataset = CaloParTDataset(pt_file)
    total_size = len(dataset)
    
    # 计算分割大小
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    # 随机分割索引
    indices = torch.randperm(total_size)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # 创建子数据集
    train_dataset = torch.utils.data.Subset(dataset, train_indices.tolist())
    val_dataset = torch.utils.data.Subset(dataset, val_indices.tolist())
    test_dataset = torch.utils.data.Subset(dataset, test_indices.tolist())
    
    # 创建数据加载器，使用自定义collate_fn
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, collate_fn=collate_fn)
    
    return train_loader, val_loader, test_loader


def train_model(train_loader, val_loader, model, device, num_epochs=100, 
                learning_rate=1e-4, weight_decay=5e-4, epsilon=0.01, loss_type='mse',
                resume_from=None, scheduler_type='plateau', scheduler_params=None):
    """训练模型
    
    Args:
        resume_from: 模型权重文件路径，如果提供则只加载模型权重
        scheduler_type: 学习率调度器类型，可选: None, 'plateau', 'step', 'cosine', 'exponential'
        scheduler_params: 调度器参数字典，如果为None则使用默认值
    """
    
    output_dir = f"./output_calopart"
    os.makedirs(output_dir, exist_ok=True)
    
    # 损失函数和优化器
    if loss_type == 'mse':
        criterion = MSELoss()
    else:
        criterion = RelativeErrorLoss(epsilon=epsilon, max_loss=100.0)
    
    # 使用更小的初始学习率
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.999))
    
    # 创建学习率调度器（可选）
    scheduler = None
    if scheduler_type is not None and scheduler_type.lower() != 'none':
        scheduler_type_lower = scheduler_type.lower()
        
        if scheduler_params is None:
            scheduler_params = {}
        
        if scheduler_type_lower == 'plateau':
            # ReduceLROnPlateau: 当验证损失不再下降时降低学习率
            default_params = {'mode': 'min', 'factor': 0.5, 'patience': 5, 'verbose': False}
            default_params.update(scheduler_params)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, **default_params)
        elif scheduler_type_lower == 'step':
            # StepLR: 每隔固定epoch降低学习率
            default_params = {'step_size': 30, 'gamma': 0.1}
            default_params.update(scheduler_params)
            scheduler = optim.lr_scheduler.StepLR(optimizer, **default_params)
        elif scheduler_type_lower == 'cosine':
            # CosineAnnealingLR: 余弦退火调度
            default_params = {'T_max': num_epochs, 'eta_min': 0}
            default_params.update(scheduler_params)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, **default_params)
        elif scheduler_type_lower == 'exponential':
            # ExponentialLR: 指数衰减
            default_params = {'gamma': 0.95}
            default_params.update(scheduler_params)
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, **default_params)
        else:
            print(f"⚠️  未知的scheduler类型: {scheduler_type}，将不使用scheduler")
            scheduler = None
    
    if scheduler is not None:
        print(f"📊 使用学习率调度器: {scheduler_type}")
    else:
        print(f"📊 不使用学习率调度器（固定学习率: {learning_rate}）")
    
    train_losses = []
    val_losses = []
    
    start_time = time.time()
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    min_delta = 1e-4
    start_epoch = 0
    
    # 如果提供了权重文件，只加载模型权重
    if resume_from is not None and os.path.exists(resume_from):
        print(f"📂 从文件加载模型权重: {resume_from}")
        
        checkpoint = torch.load(resume_from, map_location=device, weights_only=False)
        
        # 加载模型权重（支持多种格式）
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("✅ 模型权重已加载")
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
            print("✅ 模型权重已加载")
        else:
            # 如果没有找到state_dict键，尝试直接加载（只保存了权重的文件）
            try:
                model.load_state_dict(checkpoint)
                print("✅ 模型权重已加载（仅权重文件）")
            except:
                print("⚠️  无法加载模型权重，将从头开始训练")
        
        print("📋 仅加载模型权重，训练状态将重新初始化")
        print(f"📊 使用新的scheduler: {scheduler_type}")
    elif resume_from is not None:
        print(f"⚠️  文件不存在: {resume_from}，将从头开始训练")
    
    for epoch in range(start_epoch, num_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        train_preds = []
        train_targets = []
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        batch_count = 0
        skipped_count = 0
        
        for features, mask, targets in train_pbar:
            features = features.to(device)
            mask = mask.to(device)
            targets = targets.to(device)
            
            # 检查输入数据
            if torch.isnan(features).any() or torch.isinf(features).any():
                skipped_count += 1
                continue
            
            outputs = model(features, mask)
            
            # 检查输出 - 如果只有部分NaN，尝试清理而不是跳过整个batch
            if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                # 清理NaN/Inf值
                outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
            
            loss = criterion(outputs, targets)
            
            # 检查loss - 如果loss是NaN，尝试使用MSE作为fallback
            if torch.isnan(loss) or torch.isinf(loss):
                # 使用简单的MSE作为fallback
                loss = torch.mean((outputs - targets) ** 2)
                if torch.isnan(loss) or torch.isinf(loss):
                    skipped_count += 1
                    continue
            
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                optimizer.zero_grad()
                skipped_count += 1
                continue
            
            # 放宽梯度范数检查，只检查NaN/Inf
            if grad_norm > 1000:  # 只对极端情况跳过
                optimizer.zero_grad()
                skipped_count += 1
                continue
            
            optimizer.step()
            
            epoch_train_loss += loss.item()
            batch_count += 1
            train_pbar.set_postfix({'Loss': f'{loss.item():.6f}'})
            
            # 保存预测值（清理NaN后）
            outputs_clean = torch.nan_to_num(outputs.detach(), nan=0.0, posinf=1e6, neginf=-1e6)
            targets_clean = torch.nan_to_num(targets.detach(), nan=0.0, posinf=1e6, neginf=-1e6)
            train_preds.append(outputs_clean.cpu().numpy())
            train_targets.append(targets_clean.cpu().numpy())
        
        # 如果所有batch都被跳过，打印警告
        if batch_count == 0:
            print(f"警告: Epoch {epoch+1} 所有训练batch都被跳过 (跳过: {skipped_count})")
        
        # 验证阶段
        model.eval()
        epoch_val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for features, mask, targets in val_pbar:
                features = features.to(device)
                mask = mask.to(device)
                targets = targets.to(device)
                
                # 检查输入数据
                if torch.isnan(features).any() or torch.isinf(features).any():
                    continue
                
                outputs = model(features, mask)
                
                # 检查输出
                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    continue
                
                loss = criterion(outputs, targets)
                
                # 检查loss
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                epoch_val_loss += loss.item()
                val_pbar.set_postfix({'Val Loss': f'{loss.item():.6f}'})
                
                # 只保存有效的预测值
                valid_mask = ~(torch.isnan(outputs) | torch.isinf(outputs))
                if valid_mask.any():
                    val_preds.append(outputs.cpu().numpy()[valid_mask.cpu()])
                    val_targets.append(targets.cpu().numpy()[valid_mask.cpu()])
        
        # 计算平均损失（只计算实际处理的batch）
        if batch_count > 0:
            avg_train_loss = epoch_train_loss / batch_count
        else:
            avg_train_loss = 0.0
        
        avg_val_loss = epoch_val_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        # 计算指标（过滤NaN值）
        if len(train_preds) > 0:
            train_preds_all = np.concatenate(train_preds, axis=0).flatten()
            train_targets_all = np.concatenate(train_targets, axis=0).flatten()
            
            # 过滤NaN和Inf
            valid_mask = np.isfinite(train_preds_all) & np.isfinite(train_targets_all)
            if valid_mask.sum() > 0:
                train_preds_all = train_preds_all[valid_mask]
                train_targets_all = train_targets_all[valid_mask]
                train_metrics = {
                    'mae': mean_absolute_error(train_targets_all, train_preds_all),
                    'rmse': np.sqrt(mean_squared_error(train_targets_all, train_preds_all)),
                    'r2': r2_score(train_targets_all, train_preds_all)
                }
            else:
                train_metrics = {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan}
        else:
            train_metrics = {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan}
        
        if len(val_preds) > 0:
            val_preds_all = np.concatenate(val_preds, axis=0).flatten()
            val_targets_all = np.concatenate(val_targets, axis=0).flatten()
            
            # 过滤NaN和Inf
            valid_mask = np.isfinite(val_preds_all) & np.isfinite(val_targets_all)
            if valid_mask.sum() > 0:
                val_preds_all = val_preds_all[valid_mask]
                val_targets_all = val_targets_all[valid_mask]
                val_metrics = {
                    'mae': mean_absolute_error(val_targets_all, val_preds_all),
                    'rmse': np.sqrt(mean_squared_error(val_targets_all, val_preds_all)),
                    'r2': r2_score(val_targets_all, val_preds_all)
                }
            else:
                val_metrics = {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan}
        else:
            val_metrics = {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan}
        
        # 学习率调度
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                # ReduceLROnPlateau需要传入验证损失
                scheduler.step(avg_val_loss)
            else:
                # 其他scheduler只需要调用step()
                scheduler.step()
        
        # 早停检查
        improvement = best_val_loss - avg_val_loss
        if improvement > min_delta:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # 保存最佳模型权重
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
            print(f"✓ 保存最优模型 (Epoch {epoch+1}, Val Loss: {avg_val_loss:.6f}, 改善: {improvement:.6f})")
        else:
            patience_counter += 1
        
        # 不保存checkpoint，只保存最佳模型权重
        
        # 打印当前epoch的损失和指标
        current_lr = optimizer.param_groups[0]['lr']
        train_mae_str = f"{train_metrics['mae']:.6f}" if not np.isnan(train_metrics['mae']) else "NaN"
        train_rmse_str = f"{train_metrics['rmse']:.6f}" if not np.isnan(train_metrics['rmse']) else "NaN"
        train_r2_str = f"{train_metrics['r2']:.6f}" if not np.isnan(train_metrics['r2']) else "NaN"
        val_mae_str = f"{val_metrics['mae']:.6f}" if not np.isnan(val_metrics['mae']) else "NaN"
        val_rmse_str = f"{val_metrics['rmse']:.6f}" if not np.isnan(val_metrics['rmse']) else "NaN"
        val_r2_str = f"{val_metrics['r2']:.6f}" if not np.isnan(val_metrics['r2']) else "NaN"
        
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.6f} | MAE: {train_mae_str} | RMSE: {train_rmse_str} | R²: {train_r2_str}")
        print(f"                  Val Loss: {avg_val_loss:.6f} | MAE: {val_mae_str} | RMSE: {val_rmse_str} | R²: {val_r2_str}")
        
        # 每5个epoch打印一次详细进度
        if (epoch + 1) % 5 == 0:
            elapsed_time = time.time() - start_time
            print(f"                  LR: {current_lr:.6f}, Time: {elapsed_time:.1f}s")
        
        # 早停
        if patience_counter >= patience:
            print(f"早停于第 {epoch+1} 轮 (patience={patience})")
            break
    
    # 绘制loss曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 打印最优损失
    best_epoch = val_losses.index(min(val_losses)) + 1
    print(f"最优验证损失: {min(val_losses):.6f} (Epoch {best_epoch})")
    print(f"最终训练损失: {train_losses[-1]:.6f}")
    print(f"最终验证损失: {val_losses[-1]:.6f}")
    
    return train_losses, val_losses


def evaluate_model(model, test_loader, device, output_dir="./output_calopart"):
    """评估模型"""
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Evaluating")
        for features, mask, targets in test_pbar:
            features = features.to(device)
            mask = mask.to(device)
            targets = targets.to(device)
            
            outputs = model(features, mask)
            
            y_true.extend(targets.cpu().numpy())
            y_pred.extend(outputs.cpu().numpy())
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 过滤NaN和Inf
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]
    
    # 反归一化
    y_true_denorm = denormalize_energy(y_true)
    y_pred_denorm = denormalize_energy(y_pred)
    
    # 计算指标
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    mse_denorm = mean_squared_error(y_true_denorm, y_pred_denorm)
    rmse_denorm = np.sqrt(mse_denorm)
    mae_denorm = mean_absolute_error(y_true_denorm, y_pred_denorm)
    r2_denorm = r2_score(y_true_denorm, y_pred_denorm)
    
    # 打印评估结果
    print(f"\n测试集评估结果:")
    print(f"  归一化指标:")
    print(f"    MSE:  {mse:.6f}")
    print(f"    RMSE: {rmse:.6f}")
    print(f"    MAE:  {mae:.6f}")
    print(f"    R²:   {r2:.6f}")
    print(f"  反归一化指标 (GeV):")
    print(f"    MSE:  {mse_denorm:.2f}")
    print(f"    RMSE: {rmse_denorm:.2f}")
    print(f"    MAE:  {mae_denorm:.2f}")
    print(f"    R²:   {r2_denorm:.6f}")
    
    # 绘制评估结果
    plot_evaluation_results(y_true, y_pred, y_true_denorm, y_pred_denorm, output_dir)
    
    return {
        'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2,
        'mse_denorm': mse_denorm, 'rmse_denorm': rmse_denorm, 
        'mae_denorm': mae_denorm, 'r2_denorm': r2_denorm
    }


def plot_evaluation_results(y_true, y_pred, y_true_denorm, y_pred_denorm, output_dir="./output_calopart"):
    """绘制评估结果图"""
    from scipy.stats import gaussian_kde
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 主要评估结果图
    plt.figure(figsize=(18, 6))
    
    # 归一化结果 - 使用hexbin显示密度
    plt.subplot(1, 3, 1)
    plt.hexbin(y_true, y_pred, gridsize=50, cmap='Blues', alpha=0.8)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.colorbar(label='Point Density')
    plt.xlabel("True Energy (Normalized)")
    plt.ylabel("Predicted Energy (Normalized)")
    plt.title("CaloParT: Prediction vs Truth (Normalized)")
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
    plt.title("CaloParT: Prediction vs Truth (GeV)")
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
    plt.title("CaloParT: Residual Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'evaluation_results.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 详细分析图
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
    try:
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
    except:
        # 如果密度估计失败，使用简单的散点图
        plt.scatter(y_true_denorm, y_pred_denorm, alpha=0.1, s=1)
        plt.plot([y_true_denorm.min(), y_true_denorm.max()], 
                 [y_true_denorm.min(), y_true_denorm.max()], 'r--', lw=2)
        plt.xlabel("True Energy (GeV)")
        plt.ylabel("Predicted Energy (GeV)")
        plt.title("Scatter Plot (Fallback)")
        plt.grid(True, alpha=0.3)
    
    # 3. 分箱散点图
    plt.subplot(2, 3, 3)
    n_bins = 20
    x_bins = np.linspace(y_true_denorm.min(), y_true_denorm.max(), n_bins+1)
    y_bins = np.linspace(y_pred_denorm.min(), y_pred_denorm.max(), n_bins+1)
    
    H, xedges, yedges = np.histogram2d(y_true_denorm, y_pred_denorm, bins=[x_bins, y_bins])
    X, Y = np.meshgrid(xedges[:-1], yedges[:-1])
    
    plt.pcolormesh(X, Y, H.T, cmap='hot', alpha=0.8)
    plt.plot([y_true_denorm.min(), y_true_denorm.max()], 
             [y_true_denorm.min(), y_true_denorm.max()], 'r--', lw=2)
    plt.colorbar(label='Count per Bin')
    plt.xlabel("True Energy (GeV)")
    plt.ylabel("Predicted Energy (GeV)")
    plt.title("Binned Scatter Plot")
    plt.grid(True, alpha=0.3)
    
    # 4. 残差vs真实值
    residuals_denorm = y_pred_denorm - y_true_denorm
    plt.subplot(2, 3, 4)
    plt.hexbin(y_true_denorm, residuals_denorm, gridsize=50, cmap='RdBu_r', alpha=0.8)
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
    plt.savefig(os.path.join(output_dir, 'density_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='量能器ParticleTransformer训练脚本 - Layer Level版本')
    parser.add_argument('--data_file', type=str, default='parnet.pt', 
                        help='Layer level格式的PT文件路径（torch_geometric Data格式，默认: parnet.pt）')
    parser.add_argument('--batch_size', type=int, default=128, help='批大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器工作进程数')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率（默认5e-4）')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='权重衰减')
    parser.add_argument('--epsilon', type=float, default=0.01, help='相对误差损失的epsilon')
    parser.add_argument('--loss_type', type=str, default='relative', choices=['mse', 'relative'], help='损失函数类型（默认relative）')
    parser.add_argument('--embed_dim', type=int, default=32, help='Embedding维度')
    parser.add_argument('--num_heads', type=int, default=2, help='注意力头数')
    parser.add_argument('--num_layers', type=int, default=2, help='Transformer层数')
    parser.add_argument('--resume', type=str, default=None, 
                        help='从模型权重文件加载权重继续训练（例如: ./output_calopart/best_model.pth）。只加载权重，训练状态重新初始化')
    parser.add_argument('--scheduler', type=str, default='cosine', 
                        choices=['none', 'plateau', 'step', 'cosine', 'exponential'],
                        help='学习率调度器类型（默认: plateau）。none=不使用调度器，plateau=基于验证损失，step=固定步长，cosine=余弦退火，exponential=指数衰减）')
    parser.add_argument('--scheduler_factor', type=float, default=0.5, 
                        help='调度器衰减因子（plateau和exponential使用，默认: 0.5）')
    parser.add_argument('--scheduler_patience', type=int, default=5, 
                        help='调度器patience（plateau使用，默认: 5）')
    parser.add_argument('--scheduler_step_size', type=int, default=30, 
                        help='调度器步长（step使用，默认: 30）')
    parser.add_argument('--scheduler_gamma', type=float, default=0.1, 
                        help='调度器gamma（step和exponential使用，默认: 0.1）')
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 使用设备: {device}")
    
    # 检查数据文件是否存在
    if not os.path.exists(args.data_file):
        print(f"❌ 数据文件不存在: {args.data_file}")
        print(f"💡 提示: 请使用 sample/parnet/gen.py 生成 layer level 数据文件")
        return
    
    # 加载数据获取特征维度（layer level格式）
    print(f"📁 加载数据文件: {args.data_file}")
    data_list = torch.load(args.data_file, map_location='cpu', weights_only=False)
    
    if len(data_list) == 0:
        print(f"❌ 数据文件为空")
        return
    
    # 从第一个样本获取特征维度
    feature_dim = data_list[0].x.shape[1]  # 应该是4 (Z, E, N, E/N)
    num_layers_fixed = data_list[0].x.shape[0]  # 应该是40层
    
    print(f"✅ 数据加载完成")
    print(f"   特征维度: {feature_dim} (Z坐标, 能量, 击中数, E/N)")
    print(f"   固定层数: {num_layers_fixed} (40层)")
    print(f"   样本数: {len(data_list):,}")
    
    # 创建模型
    print(f"🏗️  创建模型...")
    
    # 准备scheduler参数
    scheduler_params = None
    if args.scheduler.lower() == 'plateau':
        scheduler_params = {'mode': 'min', 'factor': args.scheduler_factor, 'patience': args.scheduler_patience, 'verbose': False}
    elif args.scheduler.lower() == 'step':
        scheduler_params = {'step_size': args.scheduler_step_size, 'gamma': args.scheduler_gamma}
    elif args.scheduler.lower() == 'cosine':
        scheduler_params = {'T_max': args.epochs, 'eta_min': 0}
    elif args.scheduler.lower() == 'exponential':
        scheduler_params = {'gamma': args.scheduler_gamma}
    
    model = SimpleCaloParT(
        input_dim=feature_dim,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_layers_fixed=num_layers_fixed
    )
    
    model = model.to(device)
    
    # 打印模型结构和参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型结构:")
    print(model)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # 训练模型
    train_losses, val_losses = train_model(
        train_loader, val_loader, model, device,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epsilon=args.epsilon,
        loss_type=args.loss_type,
        resume_from=args.resume,
        scheduler_type=args.scheduler,
        scheduler_params=scheduler_params
    )
    
    # 加载最佳模型并评估
    output_dir = './output_calopart'
    model.load_state_dict(torch.load(os.path.join(output_dir, 'best_model.pth'), map_location=device, weights_only=True))
    metrics = evaluate_model(model, test_loader, device, output_dir=output_dir)


if __name__ == "__main__":
    main()

