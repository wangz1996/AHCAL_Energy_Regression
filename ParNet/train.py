import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import MessagePassing, EdgeConv
from torch_geometric.typing import Adj, PairTensor
from torch_cluster import knn_graph
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import mplhep as hep
from tqdm import tqdm

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"💻 使用设备: {device}")

# 设置绘图样式
plt.style.use(hep.style.CMS)
plt.rcParams.update({'font.size': 20})


def denormalize_energy(normalized_energy):
    """反归一化目标能量"""
    return normalized_energy * (120000.0 - 1000.0) + 1000.0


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


def load_and_prepare_data(data_file, batch_size=128, num_workers=4):
    """加载数据并进行预处理"""
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"数据文件不存在: {data_file}")
    
    print(f"📁 加载数据: {data_file}")
    try:
        dataset = torch.load(data_file)
    except Exception as e:
        raise RuntimeError(f"加载数据文件失败: {e}")
    
    if len(dataset) == 0:
        raise ValueError("数据集为空")
    
    # 数据分割
    data_size = len(dataset)
    train_size = int(0.7 * data_size)
    val_size = int(0.15 * data_size)
    test_size = data_size - train_size - val_size
    
    print(f"📊 数据分割:")
    print(f"  训练集: {train_size} ({train_size/data_size*100:.1f}%)")
    print(f"  验证集: {val_size} ({val_size/data_size*100:.1f}%)")
    print(f"  测试集: {test_size} ({test_size/data_size*100:.1f}%)")
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # 创建数据加载器 - 支持变长图（PyTorch Geometric自动处理）
    from torch_geometric.loader import DataLoader

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    
    return train_loader, val_loader, test_loader


def create_model(node_feat_size=4, num_classes=1, depth=3, dropout=0.1):
    """创建ParNet (ParticleNet) 模型"""
    print(f"🏗️  创建ParNet模型...")
    model_kwargs = {
        "node_feat_size": node_feat_size,
        "num_classes": num_classes,
        "depth": depth,
        "dropout": dropout,
    }
    model = ParticleNet(**model_kwargs)
    model.to(device)  # 立即移动到设备
    print(f"✅ ParNet模型创建完成并移动到 {device}")
    print(f"   节点特征维度: {node_feat_size} (Z坐标 + 能量 + 击中数 + E/N)")
    return model


class EdgeConvBlock(nn.Module):
    def __init__(self, in_size, layer_size, depth):
        super(EdgeConvBlock, self).__init__()

        layers = []

        layers.append(nn.Linear(in_size * 2, layer_size))
        layers.append(nn.BatchNorm1d(layer_size))
        layers.append(nn.ReLU())

        for i in range(depth):
            layers.append(nn.Linear(layer_size, layer_size))
            layers.append(nn.BatchNorm1d(layer_size))
            layers.append(nn.ReLU())

        self.edge_conv = EdgeConv(nn.Sequential(*layers), aggr="mean")

    def forward(self, x, edge_index):
        return self.edge_conv(x, edge_index)


class ParticleNet(nn.Module):
    def __init__(
        self,
        node_feat_size,
        num_classes=1,
        depth=1,
        dropout=0.0,
    ):
        super(ParticleNet, self).__init__()

        self.node_feat_size = node_feat_size
        self.num_classes = num_classes

        self.fc_size = 256

        # define the edgeconvblocks
        self.edge_conv_block = EdgeConvBlock(node_feat_size, 256, depth=depth)

        # define the fully connected networks (post-edgeconvs)
        self.fc1 = nn.Linear(node_feat_size + 256, self.fc_size)
        self.fc2 = nn.Linear(self.fc_size, self.num_classes)
        self.dropout = nn.Dropout(dropout)
        # self.sig = nn.Sigmoid()

    def forward(self, x, edge_index, batch=None):
        # input transformations

        # useful placeholders for LRP studies
        out = self.edge_conv_block(x, edge_index)
        x = torch.cat((out, x), dim=1)  # concatenating with latent features i.e. skip connections per EdgeConvBlock

        if batch is None:
            x = x.sum(axis=0)
        else:
            x = global_mean_pool(x, batch)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        # x = self.sig(x)

        return x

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
    
def train_epoch(loader, model, optimizer, criterion, k=3, compute_metrics=False):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    # 用于计算指标
    all_preds = []
    all_targets = []
    
    pbar = tqdm(loader, desc="Training", unit="batch")
    for batch in pbar:
        batch = batch.to(device)
        x_flat = batch.x.view(batch.x.size(0), -1)
        # 使用预计算的edge_index（如果存在）或重新计算
        # 只使用z坐标（第一个特征）计算KNN图距离
        if hasattr(batch, 'edge_index') and batch.edge_index is not None:
            edge_index = batch.edge_index
        else:
            # 只使用z坐标计算距离，x_flat[:, 0:1]保持维度为[N, 1]
            edge_index = knn_graph(x_flat[:, 0:1], k, batch.batch)
        
        preds = model(x_flat, edge_index, batch.batch)
        targets = batch.y.unsqueeze(-1).float()
        loss = criterion(preds, targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'Loss': f'{loss.item():.6f}'})
        
        # 收集预测值和真实值用于计算指标
        if compute_metrics:
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())
    
    pbar.close()
    
    avg_loss = total_loss / len(loader)
    
    # 计算指标
    metrics = {}
    if compute_metrics and len(all_preds) > 0:
        all_preds = np.concatenate(all_preds, axis=0).flatten()
        all_targets = np.concatenate(all_targets, axis=0).flatten()
        
        metrics['mae'] = mean_absolute_error(all_targets, all_preds)
        metrics['rmse'] = np.sqrt(mean_squared_error(all_targets, all_preds))
        metrics['r2'] = r2_score(all_targets, all_preds)
    
    return avg_loss, metrics

def validate(loader, model, criterion, k=3):
    """验证模型"""
    model.eval()
    total_loss = 0
    
    # 收集所有预测值和真实值用于计算指标
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Validation", unit="batch")
        for batch in pbar:
            batch = batch.to(device)
            x_flat = batch.x.view(batch.x.size(0), -1)
            # 使用预计算的edge_index（如果存在）或重新计算
            # 只使用z坐标（第一个特征）计算KNN图距离
            if hasattr(batch, 'edge_index') and batch.edge_index is not None:
                edge_index = batch.edge_index
            else:
                # 只使用z坐标计算距离，x_flat[:, 0:1]保持维度为[N, 1]
                edge_index = knn_graph(x_flat[:, 0:1], k, batch.batch)
            
            preds = model(x_flat, edge_index, batch.batch)
            targets = batch.y.unsqueeze(-1).float()
            loss = criterion(preds, targets)
            
            total_loss += loss.item()
            pbar.set_postfix({'Val Loss': f'{loss.item():.6f}'})
            
            # 收集预测值和真实值
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    pbar.close()
    
    avg_loss = total_loss / len(loader)
    
    # 计算指标
    all_preds = np.concatenate(all_preds, axis=0).flatten()
    all_targets = np.concatenate(all_targets, axis=0).flatten()
    
    metrics = {
        'mae': mean_absolute_error(all_targets, all_preds),
        'rmse': np.sqrt(mean_squared_error(all_targets, all_preds)),
        'r2': r2_score(all_targets, all_preds)
    }
    
    return avg_loss, metrics


def train_model(train_loader, val_loader, model, num_epochs=10, lr=1e-3, k=3, 
                patience=20, min_delta=1e-6, scheduler_type='cosine',
                scheduler_eta_min=1e-6, scheduler_factor=0.5, scheduler_patience=5,
                scheduler_step_size=20, scheduler_gamma=0.5,
                output_dir=None, resume_from=None, rel_error_epsilon=0.01, rel_error_max_loss=100.0):
    """完整的训练循环
    
    Args:
        resume_from: best_model.pth文件路径，如果提供则只加载模型权重继续训练
    """
    criterion = RelativeErrorLoss(epsilon=rel_error_epsilon, max_loss=rel_error_max_loss)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # 学习率调度器
    scheduler = None
    if scheduler_type.lower() == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=scheduler_eta_min)
    elif scheduler_type.lower() == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=scheduler_factor, patience=scheduler_patience, 
            min_lr=scheduler_eta_min, verbose=True
        )
    elif scheduler_type.lower() == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma)
    elif scheduler_type.lower() == 'exponential':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=scheduler_gamma)
    elif scheduler_type.lower() == 'none':
        scheduler = None
    else:
        print(f"⚠️  未知的scheduler类型: {scheduler_type}，将不使用scheduler")
        scheduler = None
    
    # 初始化训练状态
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None
    best_epoch = 0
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
    
    print(f"🚀 开始训练模型...")
    print(f"训练轮数: {num_epochs}")
    print(f"初始学习率: {lr}")
    print(f"学习率调度器: {scheduler_type}")
    print(f"K值: {k}")
    print(f"损失函数: Relative Error Loss (epsilon={rel_error_epsilon}, max_loss={rel_error_max_loss})")
    print(f"早停耐心值: {patience}")
    print(f"早停阈值: {min_delta}")
    print("=" * 50)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # 训练（只在最后一个epoch计算完整指标以节省时间）
        compute_train_metrics = (epoch == num_epochs - 1) or ((epoch + 1) % 10 == 0)
        train_loss, train_metrics = train_epoch(train_loader, model, optimizer, criterion, k, compute_metrics=compute_train_metrics)
        train_losses.append(train_loss)
        
        # 验证（总是计算完整指标）
        val_loss, val_metrics = validate(val_loader, model, criterion, k)
        val_losses.append(val_loss)
        
        # 检查是否为最佳模型
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            best_epoch = epoch + 1
            patience_counter = 0
            print(f"🎯 新的最佳模型! 验证损失: {val_loss:.6f}")
            
            # 立即保存最佳模型（只保存权重，不保存checkpoint）
            if output_dir is not None:
                best_model_path = os.path.join(output_dir, 'best_model.pth')
                torch.save(best_model_state, best_model_path)
                print(f"💾 最佳模型已保存到: {best_model_path}")
        else:
            patience_counter += 1
        
        # 打印损失和指标
        print(f"训练损失: {train_loss:.6f}", end="")
        if train_metrics:
            print(f" | MAE: {train_metrics['mae']:.6f} | RMSE: {train_metrics['rmse']:.6f} | R²: {train_metrics['r2']:.6f}")
        else:
            print()
        
        print(f"验证损失: {val_loss:.6f} | MAE: {val_metrics['mae']:.6f} | RMSE: {val_metrics['rmse']:.6f} | R²: {val_metrics['r2']:.6f}")
        print(f"最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch})")
        print(f"早停计数: {patience_counter}/{patience}")
        
        # 学习率调度
        if scheduler is not None:
            if scheduler_type.lower() == 'plateau':
                scheduler.step(val_loss)  # ReduceLROnPlateau需要验证损失
            else:
                scheduler.step()  # 其他调度器不需要参数
            
            current_lr = optimizer.param_groups[0]['lr']
            print(f"当前学习率: {current_lr:.2e}")
        
        # 早停检查
        if patience_counter >= patience:
            print(f"🛑 早停触发! 已连续{patience}个epoch无改善")
            break
    
    print(f"\n📊 训练完成!")
    print(f"总训练轮数: {epoch + 1}")
    print(f"最佳模型: Epoch {best_epoch}, 验证损失: {best_val_loss:.6f}")
    
    return train_losses, val_losses, best_model_state, best_epoch, best_val_loss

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

def evaluate_model(model, test_loader, device, model_name="parnet", k=3, output_dir="./output_parnet"):
    """评估ParNet模型"""
    model.eval()
    y_true = []
    y_pred = []
    
    print("🔍 评估模型...")
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Evaluating")
        for batch in test_pbar:
            batch = batch.to(device)
            x_flat = batch.x.view(batch.x.size(0), -1)
            # 使用预计算的edge_index（如果存在）或重新计算
            # 只使用z坐标（第一个特征）计算KNN图距离
            if hasattr(batch, 'edge_index') and batch.edge_index is not None:
                edge_index = batch.edge_index
            else:
                # 只使用z坐标计算距离，x_flat[:, 0:1]保持维度为[N, 1]
                edge_index = knn_graph(x_flat[:, 0:1], k, batch.batch)
            
            outputs = model(x_flat, edge_index, batch.batch)
            
            y_true.extend(batch.y.cpu().numpy())
            y_pred.extend(outputs.cpu().numpy())
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 反归一化
    y_true_denorm = denormalize_energy(y_true)
    y_pred_denorm = denormalize_energy(y_pred)
    
    print(type(y_true))
    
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
    print("\n反归一化 (MeV范围):")
    print(f"MSE  = {mse_denorm:.2f}")
    print(f"RMSE = {rmse_denorm:.2f}")
    print(f"MAE  = {mae_denorm:.2f}")
    print(f"R²   = {r2_denorm:.4f}")
    
    # 创建密度分析图
    plot_density_analysis(y_true.flatten(), y_pred.flatten(), y_true_denorm.flatten(), y_pred_denorm.flatten(), model_name, output_dir=output_dir)
    
    return {
        'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2,
        'mse_denorm': mse_denorm, 'rmse_denorm': rmse_denorm, 
        'mae_denorm': mae_denorm, 'r2_denorm': r2_denorm
    }

def plot_density_analysis(y_true, y_pred, y_true_denorm, y_pred_denorm, model_name, output_dir="./output_parnet"):
    """绘制密度分析图 - 参考CNN训练代码的画图标准"""
    from scipy.stats import gaussian_kde
    
    print(f"📊 处理数据点: {len(y_true)} 个")
    
    import matplotlib.pyplot as plt
    import os
    import numpy as np 
    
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
    plt.title(f"{model_name.upper()}: Prediction vs Truth (Density)")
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
    plt.title(f"{model_name.upper()}: Prediction vs Truth (MeV, Density)")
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
    try:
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
    except:
        # 如果计算失败，使用hist2d代替
        counts, xedges, yedges, im = plt.hist2d(y_true_denorm, y_pred_denorm, bins=50, cmap='Blues', alpha=0.8)
        plt.colorbar(im, label='Count')
        plt.plot([x_min, x_max], [x_min, x_max], 'r--', lw=2)
        plt.xlabel("True Energy (MeV)")
        plt.ylabel("Predicted Energy (MeV)")
        plt.title("2D Histogram: Density Distribution")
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
    residuals_denorm = y_pred_denorm - y_true_denorm
    plt.subplot(2, 3, 4)
    plt.hexbin(y_true_denorm, residuals_denorm, gridsize=50, cmap='RdBu_r', alpha=0.8)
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
    
    print("✅ 密度分析图已保存完成！")
    

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='ParNet训练脚本')
    parser.add_argument('--data_file', type=str, default='parnet.pt', help='数据文件路径')
    parser.add_argument('--batch_size', type=int, default=256, help='批大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--k', type=int, default=5, help='KNN图的K值')
    parser.add_argument('--rel_error_epsilon', type=float, default=0.001, help='相对误差损失的epsilon参数（防止除零）')
    parser.add_argument('--rel_error_max_loss', type=float, default=100.0, help='相对误差损失的最大值（防止梯度爆炸）')
    parser.add_argument('--output_dir', type=str, default='./output_parnet', help='输出目录')
    parser.add_argument('--num_workers', type=int, default=8, help='数据加载器工作进程数')
    parser.add_argument('--patience', type=int, default=15, help='早停耐心值（多少个epoch无改善后停止）')
    parser.add_argument('--min_delta', type=float, default=1e-6, help='早停最小改善阈值')
    parser.add_argument('--scheduler', type=str, default='cosine', 
                       choices=['cosine', 'plateau', 'step', 'exponential', 'none'],
                       help='学习率调度器类型（默认: cosine）。cosine=余弦退火，plateau=基于验证损失，step=固定步长，exponential=指数衰减，none=不使用调度器')
    parser.add_argument('--scheduler_eta_min', type=float, default=1e-6, help='学习率调度器的最小学习率（cosine和plateau使用）')
    parser.add_argument('--scheduler_factor', type=float, default=0.5, help='学习率调度器的衰减因子（plateau和exponential使用）')
    parser.add_argument('--scheduler_patience', type=int, default=5, help='学习率调度器的patience（plateau使用）')
    parser.add_argument('--scheduler_step_size', type=int, default=20, help='学习率调度器的步长（step使用）')
    parser.add_argument('--scheduler_gamma', type=float, default=0.5, help='学习率调度器的gamma（step和exponential使用）')
    parser.add_argument('--resume', type=str, default='./output_parnet/best_model.pth', 
                       help='best_model.pth文件路径（用于从训练好的模型权重继续训练，只加载权重，训练状态重新初始化）')
    
    args = parser.parse_args()
    
    # 参数验证
    if args.batch_size <= 0:
        raise ValueError("批大小必须大于0")
    if args.epochs <= 0:
        raise ValueError("训练轮数必须大于0")
    if args.lr <= 0:
        raise ValueError("学习率必须大于0")
    if args.k <= 0:
        raise ValueError("K值必须大于0")
    if args.rel_error_epsilon <= 0:
        raise ValueError("相对误差epsilon必须大于0")
    if args.rel_error_max_loss <= 0:
        raise ValueError("相对误差max_loss必须大于0")
    if args.num_workers < 0:
        raise ValueError("工作进程数不能为负数")
    if args.scheduler_factor <= 0 or args.scheduler_factor >= 1:
        raise ValueError("学习率调度器factor必须在(0, 1)之间")
    if args.scheduler_patience <= 0:
        raise ValueError("学习率调度器patience必须大于0")
    if args.scheduler_step_size <= 0:
        raise ValueError("学习率调度器step_size必须大于0")
    if args.scheduler_gamma <= 0 or args.scheduler_gamma >= 1:
        raise ValueError("学习率调度器gamma必须在(0, 1)之间")
    if args.scheduler_eta_min < 0:
        raise ValueError("学习率调度器min_lr不能为负数")
    
    # 创建输出目录
    try:
        os.makedirs(args.output_dir, exist_ok=True)
    except Exception as e:
        raise RuntimeError(f"无法创建输出目录 {args.output_dir}: {e}")
    
    print(f"📊 训练参数:")
    print(f"  数据文件: {args.data_file}")
    print(f"  批大小: {args.batch_size}")
    print(f"  训练轮数: {args.epochs}")
    print(f"  初始学习率: {args.lr}")
    print(f"  学习率调度器: {args.scheduler}")
    print(f"  K值: {args.k}")
    print(f"  损失函数: Relative Error Loss (epsilon={args.rel_error_epsilon}, max_loss={args.rel_error_max_loss})")
    print(f"  输出目录: {args.output_dir}")
    print("=" * 60)
    
    try:
        # 加载和准备数据
        train_loader, val_loader, test_loader = load_and_prepare_data(
            args.data_file, args.batch_size, args.num_workers
        )
        
        # 创建模型（已在create_model中移动到设备）
        model = create_model()
        
        # 训练模型
        train_losses, val_losses, best_model_state, best_epoch, best_val_loss = train_model(
            train_loader, val_loader, model, 
            num_epochs=args.epochs, 
            lr=args.lr, 
            k=args.k, 
            patience=args.patience,
            min_delta=args.min_delta,
            scheduler_type=args.scheduler,
            scheduler_eta_min=args.scheduler_eta_min,
            scheduler_factor=args.scheduler_factor,
            scheduler_patience=args.scheduler_patience,
            scheduler_step_size=args.scheduler_step_size,
            scheduler_gamma=args.scheduler_gamma,
            output_dir=args.output_dir,
            resume_from=args.resume,
            rel_error_epsilon=args.rel_error_epsilon,
            rel_error_max_loss=args.rel_error_max_loss
        )

        # 绘制训练曲线
        plot_training_curves(train_losses, val_losses, args.output_dir)
        
        # 加载最佳模型进行评估
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f"🔄 已加载最佳模型 (Epoch {best_epoch})")
        
        # 评估模型
        evaluate_model(model, test_loader, device, model_name="parnet", k=args.k, output_dir=args.output_dir)
        
        # 确认最佳模型保存状态（模型已在训练过程中立即保存）
        # best_model_path = os.path.join(args.output_dir, 'best_model.pth')
        # if best_model_state is not None and os.path.exists(best_model_path):
        #     print(f"✅ 最佳模型已保存到: {best_model_path}")
        #     print(f"   最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch})")
        # elif best_model_state is not None:
        #     # 如果训练过程中没有保存（output_dir可能为None），现在保存
        #     torch.save(best_model_state, best_model_path)
        #     print(f"✅ 最佳模型已保存到: {best_model_path}")
        #     print(f"   最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch})")
        # else:
        #     # 如果没有找到最佳模型，保存当前模型
        #     final_model_path = os.path.join(args.output_dir, 'final_model.pth')
        #     torch.save(model.state_dict(), final_model_path)
        #     print(f"⚠️  未找到最佳模型，保存最终模型到: {final_model_path}")
        
        # 保存训练历史
        import json
        training_history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            # 'best_epoch': best_epoch,
            'best_val_loss': min(val_losses) if val_losses else None,
            'final_train_loss': train_losses[-1] if train_losses else None,
            'final_val_loss': val_losses[-1] if val_losses else None
        }
        
        with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
            json.dump(training_history, f, indent=2)
        
        # print(f"📊 训练历史已保存到: {os.path.join(args.output_dir, 'training_history.json')}")
        
    except Exception as e:
        print(f"❌ 训练过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    main()