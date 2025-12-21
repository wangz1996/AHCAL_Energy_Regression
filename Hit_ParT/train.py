#!/usr/bin/env python
# coding: utf-8
"""
量能器能量回归训练脚本 - 基于自定义CaloTransformer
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
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，直接保存图片不显示
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import argparse
from tqdm import tqdm

# 使用自定义的CaloTransformer模型，不再依赖ParticleTransformer


class CaloTransformer(nn.Module):
    """专门用于量能器能量回归的Transformer模型
    
    使用Transformer编码器进行hit级别的特征提取，然后添加总能量（sumE）进行能量回归。
    
    输入特征：
    - features: (B, max_hits, 4) - hit特征，只使用xyze
      * norm_x: 归一化x坐标 [0, 1]
      * norm_y: 归一化y坐标 [0, 1]
      * norm_z: 归一化z坐标 [0, 1]
      * normalized_energy: 归一化能量 [0, 1]
    - vectors: (B, max_hits, 4) - Lorentz四向量 [px, py, pz, E]，使用归一化的xyze（可选，可用于位置编码）
    - mask: (B, max_hits) - mask，1表示有效hit，0表示padding
    - sumE: (B,) - 归一化的总能量（可选）
    
    输出：
    - output: (B,) - 归一化的能量预测值
    """
    
    def __init__(self, input_dim=4, embed_dim=128, num_heads=8, 
                 num_layers=4, dim_feedforward=None, dropout=0.1, 
                 activation='gelu', use_vectors=True, **kwargs):
        super().__init__()
        
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.use_vectors = use_vectors
        
        # 如果使用vectors，可以将vectors信息融合到特征中
        if use_vectors:
            # 将features和vectors拼接：features (4) + vectors (4) = 8维
            self.input_proj = nn.Linear(input_dim + 4, embed_dim)
        else:
            self.input_proj = nn.Linear(input_dim, embed_dim)
        
        # 初始化输入投影层
        nn.init.xavier_uniform_(self.input_proj.weight, gain=1.0)
        nn.init.zeros_(self.input_proj.bias)
        
        # Transformer编码器配置
        if dim_feedforward is None:
            dim_feedforward = embed_dim * 4
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,  # 使用batch_first格式
            norm_first=True,  # Pre-norm，更稳定
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 回归头：Transformer特征 + sumE（总能量）-> 能量预测
        # 输入维度：embed_dim + 1
        #   - embed_dim: Transformer提取的全局特征
        #   - +1: 归一化的总能量（sumE）
        # 全连接层结构：(embed_dim + 1) -> 128 -> 1 (简化以减少过拟合)
        # 使用更简单的回归头，减少参数量
        self.regression_head = nn.Sequential(
            nn.Linear(embed_dim + 1, 128),  # 第一层：输入包含Transformer特征和总能量
            nn.LayerNorm(128),
            nn.GELU() if activation == 'gelu' else nn.ReLU(),
            nn.Dropout(dropout * 1.5),  # 增加dropout以增强正则化
            nn.Linear(128, 1)  # 输出层：回归预测值
        )
        
        # 初始化回归头
        for m in self.regression_head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
    
    def forward(self, features, vectors=None, mask=None, sumE=None):
        """
        Args:
            features: (B, max_hits, 4) - hit特征，只使用xyze（归一化x, y, z坐标 + 归一化能量）
            vectors: (B, max_hits, 4) - Lorentz四向量 [px, py, pz, E]，使用归一化的xyze（可选）
            mask: (B, max_hits) - mask，1表示有效hit，0表示padding
            sumE: (B,) 或标量 - 归一化的总能量（可选）
        
        Returns:
            output: (B,) - 归一化的能量预测值
        """
        # 清理输入
        features = torch.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 如果使用vectors，将其与features拼接
        if self.use_vectors and vectors is not None:
            vectors = torch.nan_to_num(vectors, nan=0.0, posinf=1e6, neginf=-1e6)
            # 拼接features和vectors: (B, max_hits, 4) + (B, max_hits, 4) -> (B, max_hits, 8)
            x = torch.cat([features, vectors], dim=-1)
        else:
            x = features
        
        # 投影到embedding空间
        x = self.input_proj(x)  # (B, max_hits, embed_dim)
        
        # 处理mask：应用mask（将padding位置设为0）
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)  # (B, max_hits, 1)
            x = x * mask_expanded
            
            # Transformer期望的padding_mask：True表示padding位置
            padding_mask = (1 - mask).bool()  # (B, max_hits)
        else:
            padding_mask = None
        
        # Transformer编码
        x = self.transformer(x, src_key_padding_mask=padding_mask)  # (B, max_hits, embed_dim)
        
        # 再次应用mask（确保padding位置为0）
        if mask is not None:
            x = x * mask_expanded
        
        # 全局平均池化（只对有效hit）
        if mask is not None:
            mask_sum = mask.sum(dim=1, keepdim=True)  # (B, 1)
            mask_sum = torch.clamp(mask_sum, min=1.0)  # 确保至少为1，避免除零
            x = x.sum(dim=1) / mask_sum  # (B, embed_dim)
        else:
            x = x.mean(dim=1)  # (B, embed_dim)
        
        # 清理中间结果
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 处理sumE（总能量）：确保是 (B, 1) 形状，准备添加到全连接层
        if sumE is not None:
            if sumE.dim() == 0:
                # 标量 -> (1, 1)
                sumE = sumE.unsqueeze(0).unsqueeze(0)
            elif sumE.dim() == 1:
                # (B,) -> (B, 1)
                sumE = sumE.unsqueeze(1)
            # 如果已经是 (B, 1)，直接使用
        else:
            # 如果没有提供sumE，使用零填充（向后兼容）
            batch_size = x.size(0)
            sumE = torch.zeros(batch_size, 1, device=x.device, dtype=x.dtype)
        
        # 将总能量（sumE）拼接到Transformer特征中，作为全连接层的额外输入
        # x: (B, embed_dim) - Transformer提取的全局特征
        # sumE: (B, 1) - 归一化的总能量
        # 拼接后: (B, embed_dim + 1) - 包含Transformer特征和总能量
        x = torch.cat([x, sumE], dim=1)  # (B, embed_dim + 1)
        
        # 通过全连接层进行回归预测（输入包含Transformer特征和总能量）
        output = self.regression_head(x)  # (B, 1)
        output = output.squeeze(-1)  # (B,)
        
        # 限制输出范围在合理区间（归一化后的能量应该在[0,1]附近）
        output = torch.clamp(output, min=-1.0, max=2.0)
        
        # 最终检查
        output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)
        return output


def normalize_energy(E, min_val=1000.0, max_val=120000.0):
    """能量归一化"""
    return (E - min_val) / (max_val - min_val)


def denormalize_energy(normalized_E, min_val=1000.0, max_val=120000.0):
    """反归一化能量"""
    return normalized_E * (max_val - min_val) + min_val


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
    """量能器Transformer数据集"""
    
    def __init__(self, pt_file, indices=None):
        """
        Args:
            pt_file: PT文件路径
            indices: 数据索引列表，用于数据分割
        """
        self.pt_file = pt_file
        
        data = torch.load(pt_file, map_location='cpu', weights_only=False)
        
        self.hit_features = data['hit_features']  # (N, max_hits, feature_dim)
        self.hit_vectors = data['hit_vectors']  # (N, max_hits, 4)
        self.hit_mask = data['hit_mask']  # (N, max_hits)
        self.targets = data['targets']  # (N,)
        
        # 加载总能量（如果存在）
        if 'sumE' in data:
            self.sumE = data['sumE']  # (N,) - 归一化的总能量
        else:
            # 如果没有sumE，使用零填充（向后兼容）
            self.sumE = torch.zeros(len(self.targets), dtype=torch.float32)
            print("⚠️  数据中没有sumE字段，将使用零填充")
        
        # 数据清理：替换NaN和Inf
        self.hit_features = torch.nan_to_num(self.hit_features, nan=0.0, posinf=1e6, neginf=-1e6)
        self.hit_vectors = torch.nan_to_num(self.hit_vectors, nan=0.0, posinf=1e6, neginf=-1e6)
        self.targets = torch.nan_to_num(self.targets, nan=0.0, posinf=1e6, neginf=-1e6)
        self.sumE = torch.nan_to_num(self.sumE, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 设置索引
        if indices is not None:
            self.indices = indices
        else:
            self.indices = list(range(len(self.targets)))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        
        features = self.hit_features[real_idx].float()  # (max_hits, feature_dim)
        vectors = self.hit_vectors[real_idx].float()  # (max_hits, 4)
        mask = self.hit_mask[real_idx].float()  # (max_hits,)
        target = self.targets[real_idx].float()
        sumE = self.sumE[real_idx].float()  # 标量 - 归一化的总能量
        
        # 再次检查并清理NaN
        features = torch.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
        vectors = torch.nan_to_num(vectors, nan=0.0, posinf=1e6, neginf=-1e6)
        target = torch.nan_to_num(target, nan=0.0, posinf=1e6, neginf=-1e6)
        sumE = torch.nan_to_num(sumE, nan=0.0, posinf=1e6, neginf=-1e6)
        
        return features, vectors, mask, target, sumE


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
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader


def train_model(train_loader, val_loader, model, device, num_epochs=100, 
                learning_rate=1e-4, weight_decay=5e-4, epsilon=0.01, loss_type='mse',
                optimizer=None, scheduler=None):
    """训练模型
    
    Args:
        optimizer: 优化器，如果为None则创建默认的AdamW
        scheduler: 学习率调度器，如果为None则使用默认的ReduceLROnPlateau
    """
    
    output_dir = f"./output_ihep"
    os.makedirs(output_dir, exist_ok=True)
    
    # 损失函数和优化器
    if loss_type == 'mse':
        criterion = MSELoss()
    else:
        criterion = RelativeErrorLoss(epsilon=epsilon, max_loss=100.0)
    
    # 如果没有提供optimizer，创建默认的AdamW
    if optimizer is None:
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.999))
    
    # 如果没有提供scheduler，使用默认的ReduceLROnPlateau
    if scheduler is None:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=False)
    
    # 检查scheduler类型，决定如何调用step()
    scheduler_requires_metric = isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau)
    
    train_losses = []
    val_losses = []
    
    start_time = time.time()
    best_val_loss = float('inf')
    patience = 20
    patience_counter = 0
    min_delta = 1e-4
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        train_preds = []
        train_targets = []
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        batch_count = 0
        skipped_count = 0
        
        for features, vectors, mask, targets, sumE in train_pbar:
            features = features.to(device)
            vectors = vectors.to(device)
            mask = mask.to(device)
            targets = targets.to(device)
            sumE = sumE.to(device)
            
            # 检查输入数据
            if torch.isnan(features).any() or torch.isinf(features).any():
                skipped_count += 1
                continue
            
            outputs = model(features, vectors, mask, sumE=sumE)
            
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
        val_batch_count = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
            for features, vectors, mask, targets, sumE in val_pbar:
                features = features.to(device)
                vectors = vectors.to(device)
                mask = mask.to(device)
                targets = targets.to(device)
                sumE = sumE.to(device)
                
                # 检查输入数据
                if torch.isnan(features).any() or torch.isinf(features).any():
                    continue
                
                outputs = model(features, vectors, mask, sumE=sumE)
                
                # 检查输出
                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    continue
                
                loss = criterion(outputs, targets)
                
                # 检查loss
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                epoch_val_loss += loss.item()
                val_batch_count += 1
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
        
        if val_batch_count > 0:
            avg_val_loss = epoch_val_loss / val_batch_count
        else:
            avg_val_loss = float('inf')  # 如果所有batch都被跳过，设置为inf
        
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
        if scheduler_requires_metric:
            # ReduceLROnPlateau需要传入指标值
            if np.isfinite(avg_val_loss):
                scheduler.step(avg_val_loss)
            else:
                # 如果验证损失是inf，跳过学习率调度
                print(f"⚠️  警告: Epoch {epoch+1} 验证损失无效 (inf)，跳过学习率调度")
        else:
            # 其他scheduler（CosineAnnealingLR, StepLR, ExponentialLR）不需要参数
            scheduler.step()
        
        # 早停检查 - 只有当验证损失有效时才进行
        if np.isfinite(avg_val_loss):
            improvement = best_val_loss - avg_val_loss
            if improvement > min_delta:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
                print(f"✓ 保存最优模型 (Epoch {epoch+1}, Val Loss: {avg_val_loss:.6f}, 改善: {improvement:.6f})")
            else:
                patience_counter += 1
        else:
            # 如果验证损失无效，增加patience_counter但不更新best_val_loss
            patience_counter += 1
            print(f"⚠️  警告: Epoch {epoch+1} 验证损失无效 (inf)，跳过早停检查")
        
        # 打印当前epoch的损失和指标
        current_lr = optimizer.param_groups[0]['lr']
        train_mae_str = f"{train_metrics['mae']:.6f}" if not np.isnan(train_metrics['mae']) else "NaN"
        train_rmse_str = f"{train_metrics['rmse']:.6f}" if not np.isnan(train_metrics['rmse']) else "NaN"
        train_r2_str = f"{train_metrics['r2']:.6f}" if not np.isnan(train_metrics['r2']) else "NaN"
        val_mae_str = f"{val_metrics['mae']:.6f}" if not np.isnan(val_metrics['mae']) else "NaN"
        val_rmse_str = f"{val_metrics['rmse']:.6f}" if not np.isnan(val_metrics['rmse']) else "NaN"
        val_r2_str = f"{val_metrics['r2']:.6f}" if not np.isnan(val_metrics['r2']) else "NaN"
        
        train_loss_str = f"{avg_train_loss:.6f}" if np.isfinite(avg_train_loss) else "inf"
        val_loss_str = f"{avg_val_loss:.6f}" if np.isfinite(avg_val_loss) else "inf"
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss_str} | MAE: {train_mae_str} | RMSE: {train_rmse_str} | R²: {train_r2_str}")
        print(f"                  Val Loss: {val_loss_str} | MAE: {val_mae_str} | RMSE: {val_rmse_str} | R²: {val_r2_str}")
        
        # 每5个epoch打印一次详细进度
        if (epoch + 1) % 5 == 0:
            elapsed_time = time.time() - start_time
            print(f"                  LR: {current_lr:.6f}, Time: {elapsed_time:.1f}s")
        
        # 早停
        if patience_counter >= patience:
            print(f"早停于第 {epoch+1} 轮 (patience={patience})")
            break
    
    # 绘制loss曲线 - 过滤inf值
    plt.figure(figsize=(10, 6))
    # 过滤inf值用于绘图
    train_losses_plot = [v if np.isfinite(v) else None for v in train_losses]
    val_losses_plot = [v if np.isfinite(v) else None for v in val_losses]
    plt.plot(train_losses_plot, label='Training Loss', marker='o', markersize=3)
    plt.plot(val_losses_plot, label='Validation Loss', marker='s', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 打印最优损失 - 过滤inf值
    valid_val_losses = [v for v in val_losses if np.isfinite(v)]
    if valid_val_losses:
        best_val_loss_value = min(valid_val_losses)
        best_epoch = val_losses.index(best_val_loss_value) + 1
        print(f"最优验证损失: {best_val_loss_value:.6f} (Epoch {best_epoch})")
    else:
        print(f"⚠️  警告: 没有有效的验证损失值")
    
    final_train_loss = train_losses[-1] if np.isfinite(train_losses[-1]) else float('inf')
    final_val_loss = val_losses[-1] if np.isfinite(val_losses[-1]) else float('inf')
    train_loss_str = f"{final_train_loss:.6f}" if np.isfinite(final_train_loss) else "inf"
    val_loss_str = f"{final_val_loss:.6f}" if np.isfinite(final_val_loss) else "inf"
    print(f"最终训练损失: {train_loss_str}")
    print(f"最终验证损失: {val_loss_str}")
    
    return train_losses, val_losses


def evaluate_model(model, test_loader, device, output_dir="./output_ihep"):
    """评估模型"""
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Evaluating")
        for features, vectors, mask, targets, sumE in test_pbar:
            features = features.to(device)
            vectors = vectors.to(device)
            mask = mask.to(device)
            targets = targets.to(device)
            sumE = sumE.to(device)
            
            outputs = model(features, vectors, mask, sumE=sumE)
            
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


def plot_evaluation_results(y_true, y_pred, y_true_denorm, y_pred_denorm, output_dir="./output_ihep"):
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
    plt.title("CaloTransformer: Prediction vs Truth (Normalized)")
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
    plt.title("CaloTransformer: Prediction vs Truth (GeV)")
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
    plt.title("CaloTransformer: Residual Distribution")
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
    parser = argparse.ArgumentParser(description='量能器CaloTransformer训练脚本')
    parser.add_argument('--data_file', type=str, default='part.pt', 
                        help='粒子集合格式的PT文件路径（默认: part.pt）')
    parser.add_argument('--batch_size', type=int, default=2048, help='批大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器工作进程数')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率（默认1e-4，降低以减少过拟合）')
    parser.add_argument('--weight_decay', type=float, default=1e-3, help='权重衰减（默认1e-3，增加以减少过拟合）')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout率（默认0.2，增加以减少过拟合）')
    parser.add_argument('--epsilon', type=float, default=0.001, help='相对误差损失的epsilon')
    parser.add_argument('--loss_type', type=str, default='relative', choices=['mse', 'relative'], help='损失函数类型（默认relative）')
    parser.add_argument('--embed_dim', type=int, default=32, help='Embedding维度')
    parser.add_argument('--num_heads', type=int, default=4, help='注意力头数')
    parser.add_argument('--num_layers', type=int, default=1, help='Transformer层数')
    parser.add_argument('--max_hits', type=int, default=128, help='最大粒子数（默认128，需与sample.py一致，会自动从数据中读取实际值）')
    
    # Scheduler参数
    parser.add_argument('--scheduler_type', type=str, default='ReduceLROnPlateau', 
                        choices=['ReduceLROnPlateau', 'CosineAnnealingLR', 'StepLR', 'ExponentialLR', 'None'],
                        help='学习率调度器类型（默认ReduceLROnPlateau）')
    parser.add_argument('--scheduler_factor', type=float, default=0.5, 
                        help='ReduceLROnPlateau的factor参数（默认0.5）')
    parser.add_argument('--scheduler_patience', type=int, default=5, 
                        help='ReduceLROnPlateau的patience参数（默认5）')
    parser.add_argument('--scheduler_step_size', type=int, default=10, 
                        help='StepLR的step_size参数（默认10）')
    parser.add_argument('--scheduler_gamma', type=float, default=0.1, 
                        help='StepLR/ExponentialLR的gamma参数（默认0.1）')
    parser.add_argument('--scheduler_T_max', type=int, default=50, 
                        help='CosineAnnealingLR的T_max参数（默认50）')
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 检查数据文件是否存在
    if not os.path.exists(args.data_file):
        print(f"❌ 数据文件不存在: {args.data_file}")
        return
    
    # 加载数据获取特征维度
    print(f"📁 加载数据文件: {args.data_file}")
    data = torch.load(args.data_file, map_location='cpu', weights_only=False)
    feature_dim = data['hit_features'].shape[-1]
    max_hits_actual = data['hit_features'].shape[1]
    
    print(f"✅ 数据加载完成")
    print(f"   特征维度: {feature_dim}")
    print(f"   最大粒子数: {max_hits_actual}")
    print(f"   样本数: {len(data['targets']):,}")
    
    # 检查max_hits是否匹配
    if args.max_hits != max_hits_actual:
        args.max_hits = max_hits_actual
    
    # 创建模型 - 使用自定义CaloTransformer架构
    print("✅ 使用自定义CaloTransformer架构")
    print(f"   输入特征维度: {feature_dim}")
    if feature_dim == 4:
        print(f"   特征: 归一化x坐标 + 归一化y坐标 + 归一化z坐标 + 归一化能量 (xyze)")
    else:
        print(f"   ⚠️  警告: 特征维度不是4，当前为 {feature_dim}，请检查数据生成脚本")
    print(f"   Embed维度: {args.embed_dim}")
    print(f"   注意力头数: {args.num_heads}")
    print(f"   Transformer层数: {args.num_layers}")
    
    model = CaloTransformer(
        input_dim=feature_dim,  # 4 (xyze)
        embed_dim=args.embed_dim,  # 128
        num_heads=args.num_heads,  # 8
        num_layers=args.num_layers,  # 4
        dim_feedforward=args.embed_dim * 4,  # 512
        dropout=args.dropout,  # 使用命令行参数，默认0.2以减少过拟合
        activation='gelu',
        use_vectors=False,  # 使用vectors信息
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
    
    # 创建优化器（需要在创建scheduler之前）
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    
    # 创建学习率调度器
    scheduler = None
    if args.scheduler_type != 'None':
        if args.scheduler_type == 'ReduceLROnPlateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=args.scheduler_factor, 
                patience=args.scheduler_patience, verbose=False
            )
        elif args.scheduler_type == 'CosineAnnealingLR':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.scheduler_T_max
            )
        elif args.scheduler_type == 'StepLR':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer, step_size=args.scheduler_step_size, gamma=args.scheduler_gamma
            )
        elif args.scheduler_type == 'ExponentialLR':
            scheduler = optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=args.scheduler_gamma
            )
        print(f"✅ 使用学习率调度器: {args.scheduler_type}")
    else:
        print("✅ 不使用学习率调度器")
    
    # 训练模型
    train_losses, val_losses = train_model(
        train_loader, val_loader, model, device,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epsilon=args.epsilon,
        loss_type=args.loss_type,
        optimizer=optimizer,
        scheduler=scheduler
    )
    
    # 加载最佳模型并评估
    output_dir = './output_ihep'
    model.load_state_dict(torch.load(os.path.join(output_dir, 'best_model.pth'), map_location=device, weights_only=True))
    metrics = evaluate_model(model, test_loader, device, output_dir=output_dir)


if __name__ == "__main__":
    main()

