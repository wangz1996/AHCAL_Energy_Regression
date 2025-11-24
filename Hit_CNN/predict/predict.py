#!/usr/bin/env python
# coding: utf-8
"""
CNN模型推理脚本：从ROOT文件读取数据，使用训练好的CNN模型进行预测，并保存结果
"""

import torch
import torch.nn as nn
import numpy as np
import ROOT
import array
import os
import argparse
from tqdm import tqdm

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
    def __init__(self, input_channels=40, filter_list=[64, 128], units=[1]):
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
        # CNN特征(128) + 能量总和(1) = 129 -> FC(256, dropout=0.5) -> FC_out(1)
        fc_input_dim = 128  # ResNet输出的特征维度
        
        self.fc1 = FC(fc_input_dim + sumE_dim, 256, dropout_p=dropout_p, name='fc1')  # 从512减少到256
        self.fc_out = nn.Linear(256, 1)  # 回归任务，输出1维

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
        
        # 全连接层: 129 -> 256 -> 1 (FC层维度已减少)
        x = self.fc1(combined_features)  # (B, 256)
        x = self.fc_out(x)  # (B, 1)
        
        return x.view(-1)

def denormalize_energy(normalized_E):
    """反归一化能量 - 与train.py的线性归一化保持一致"""
    # 使用固定范围: 1000 - 120000 MeV
    return normalized_E * (120000.0 - 1000.0) + 1000.0

def normalize_energy_sum(sumE_MeV):
    """归一化能量总和到[0,1]范围 - 与train.py保持一致"""
    # 使用与train.py相同的归一化方法
    return sumE_MeV / 2200.0

def normalize_hit(E):
    """击中能量归一化 - 与gen.py和train.py保持一致"""
    # 使用实际数据范围: 0.50 - 239.79 MeV
    return (E - 0.50) / (239.79 - 0.50)

def denormalize_hit(normalized_E):
    """反归一化击中能量 - 与gen.py和train.py保持一致"""
    return normalized_E * (239.79 - 0.50) + 0.50

def get_mlp_normalization_ranges(mlp_data_file=None):
    """从MLP训练数据中获取真实的归一化范围"""
    if mlp_data_file is None:
        # 默认MLP数据文件路径
        mlp_data_file = '/home/wangzhen/CEPC/AHCAL/energy/MLP/mlp.pt'
    
    try:
        data = torch.load(mlp_data_file, map_location='cpu', weights_only=True)
        if 'original_ranges' in data:
            ranges = data['original_ranges']
            return {
                'E_min': ranges.get('E_min', 0.0),
                'E_max': ranges.get('E_max', 1000.0),
                'N_min': ranges.get('N_min', 0.0),
                'N_max': ranges.get('N_max', 324.0),
                'EoN_min': ranges.get('EoN_min', 0.0),
                'EoN_max': ranges.get('EoN_max', 100.0)
            }
    except Exception as e:
        print(f"⚠️  无法加载MLP数据文件 {mlp_data_file}: {e}")
    
    # 返回默认范围
    print("⚠️  使用默认归一化范围，可能与MLP训练数据不匹配")
    return {
        'E_min': 0.0, 'E_max': 1000.0,
        'N_min': 0.0, 'N_max': 324.0,
        'EoN_min': 0.0, 'EoN_max': 100.0
    }

def extract_mlp_features_batch(voxels_batch, normalization_ranges):
    """批量从体素数据提取MLP特征 (E, N, E/N) - 向量化版本"""
    batch_size = voxels_batch.shape[0]
    
    # 反归一化体素数据到原始击中能量范围
    voxel_denorm = voxels_batch * (239.79 - 0.50) + 0.50  # 反归一化击中能量
    
    # E: 每层总能量 (batch_size, 40)
    layer_energies_orig = torch.sum(voxel_denorm, dim=(2, 3))  # (batch_size, 40)
    
    # N: 每层击中数 (batch_size, 40)
    layer_hit_counts_orig = torch.sum((voxels_batch > 0).float(), dim=(2, 3))  # (batch_size, 40)
    
    # E/N: 每层平均能量 (batch_size, 40)
    layer_avg_energies_orig = torch.zeros_like(layer_energies_orig)
    mask = layer_hit_counts_orig > 0
    layer_avg_energies_orig[mask] = layer_energies_orig[mask] / layer_hit_counts_orig[mask]
    
    # 获取归一化范围
    E_min = normalization_ranges['E_min']
    E_max = normalization_ranges['E_max']
    N_min = normalization_ranges['N_min']
    N_max = normalization_ranges['N_max']
    EoN_min = normalization_ranges['EoN_min']
    EoN_max = normalization_ranges['EoN_max']
    
    # 归一化到[0,1]范围
    E_normalized = torch.clamp((layer_energies_orig - E_min) / (E_max - E_min), 0, 1)
    N_normalized = torch.clamp((layer_hit_counts_orig - N_min) / (N_max - N_min), 0, 1)
    EoN_normalized = torch.clamp((layer_avg_energies_orig - EoN_min) / (EoN_max - EoN_min), 0, 1)
    
    # 拼接特征: [E1, E2, ..., E40, N1, N2, ..., N40, E1/N1, E2/N2, ..., E40/N40]
    features = torch.cat([E_normalized, N_normalized, EoN_normalized], dim=1)  # (batch_size, 120)
    
    return features

def extract_mlp_features(voxel, normalization_ranges=None):
    """从体素数据提取MLP特征 (E, N, E/N) - 带归一化"""
    # 获取归一化范围
    if normalization_ranges is None:
        normalization_ranges = get_mlp_normalization_ranges()
    
    # 使用批量版本处理单个样本
    voxel_batch = voxel.unsqueeze(0)  # (1, 40, 18, 18)
    features_batch = extract_mlp_features_batch(voxel_batch, normalization_ranges)
    return features_batch.squeeze(0)  # (120,)

def load_model(model_path):
    """加载Hybrid CNN模型"""
    print(f"📁 加载Hybrid CNN模型: {model_path}")
    
    # 创建模型 - 使用sumE_dim=1匹配训练脚本
    model = HybridCNN(input_shape=(40, 18, 18), sumE_dim=1, dropout_p=0.3)
    
    # 尝试加载模型权重
    try:
        try:
            state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        except TypeError:
            # 旧版本PyTorch不支持weights_only参数
            state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict)
        model.eval()
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None
    
    print(f"✅ Hybrid CNN模型加载完成")
    print(f"  模型结构: ResNet2D + 129→256→1 (CNN:128 + 能量总和:1) - 简化版")
    print(f"  ResNet2D主干: filter_list=[64, 128], units=[1] - 已大幅简化")
    print(f"  残差块数: 1个 (Stage1:1个) - 进一步减少以降低模型复杂度")
    print(f"  BatchNorm: 每个残差块都有")
    print(f"  全局池化: AdaptiveAvgPool2d(1)")
    print(f"  Dropout: 0.5 (FC层，已增加以改善过拟合)")
    print(f"  权重初始化: Kaiming(Conv) + Xavier(FC)")
    print(f"  模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    return model

def create_voxel_data(Hit_X, Hit_Y, Hit_Z, Hit_E):
    """从击中数据创建体素数据"""
    # 初始化体素数组 (40, 18, 18)
    voxel = np.zeros((40, 18, 18), dtype=np.float32)
    
    for i in range(Hit_X.size()):
        if Hit_E[i] < 0.5:  # 过滤低能击中
            continue
            
        # 计算体素索引
        idx_x = int(round((Hit_X[i] + 342.551) / 40.3))
        idx_y = int(round((Hit_Y[i] + 340.557) / 40.3))
        idx_z = int(round(Hit_Z[i] / 30.))
        
        # 检查索引范围并限制在有效范围内
        idx_x = max(0, min(17, idx_x))
        idx_y = max(0, min(17, idx_y))
        idx_z = max(0, min(39, idx_z))
        
        # 使用与预处理时相同的归一化方法和索引顺序
        normalized_energy = normalize_hit(Hit_E[i])
        voxel[idx_z, idx_x, idx_y] = normalized_energy  # 修正：与预处理脚本保持一致
    
    return voxel

def process_root_file(input_file, model, output_file=None, batch_size=100):
    """处理ROOT文件，使用Hybrid CNN模型进行预测并保存结果"""
    
    print(f"📁 读取ROOT文件: {input_file}")
    file = ROOT.TFile.Open(input_file, "READ")
    tree = file.Get("EventTree")
    
    # 设置分支地址
    Hit_X = ROOT.std.vector('double')()
    Hit_Y = ROOT.std.vector('double')()
    Hit_Z = ROOT.std.vector('double')()
    Hit_E = ROOT.std.vector('double')()
    Energy = array.array('d', [0])
    Truth_KE = array.array('d', [0])
    
    tree.SetBranchAddress("Hit_X", Hit_X)
    tree.SetBranchAddress("Hit_Y", Hit_Y)
    tree.SetBranchAddress("Hit_Z", Hit_Z)
    tree.SetBranchAddress("Hit_Energy", Hit_E)
    tree.SetBranchAddress("Energy_HCAL", Energy)
    tree.SetBranchAddress("ParticleKinEnergy", Truth_KE)
    
    n_entries = tree.GetEntries()
    print(f"📊 总事件数: {n_entries:,}")
    
    # 处理数据
    all_voxels = []
    all_sumE = []
    all_truth_ke = []
    valid_indices = []
    
    print("🔄 处理事件数据...")
    for i in tqdm(range(50000), desc="Processing events"):
        tree.GetEntry(i)
        
        # 过滤条件
        # if Energy[0] < 100.:
        #     continue
        
        # 创建体素数据
        voxel = create_voxel_data(Hit_X, Hit_Y, Hit_Z, Hit_E)
        
        # 检查体素数据是否有效
        # if voxel.sum() < 1.0:  # 至少要有1GeV的能量
        #     continue
        
        # 计算能量总和（与train.py中的HybridDataset保持一致）
        # 方法：先反归一化voxel，求和，再归一化
        # voxel中的每个元素都是归一化的hit能量[0,1]
        # 1. 反归一化voxel到原始hit能量范围 [0.50, 239.79] MeV
        voxel_denorm = voxel * (239.79 - 0.50) + 0.50
        # 2. 计算总能量（MeV）
        sumE_MeV = np.sum(voxel_denorm)
        # 3. 归一化总能量到[0,1]范围（使用与train.py相同的归一化方法）
        sumE_norm = normalize_energy_sum(sumE_MeV)
        
        all_voxels.append(voxel)
        all_sumE.append(sumE_norm)  # 保存归一化后的总能量
        all_truth_ke.append(Truth_KE[0])
        valid_indices.append(i)
    
    if not all_voxels:
        print("❌ 没有有效事件")
        file.Close()
        return None
    
    print(f"✅ 有效事件数: {len(all_voxels):,}")
    
    # 转换为张量
    voxels_tensor = torch.tensor(np.array(all_voxels), dtype=torch.float32)
    sumE_tensor = torch.tensor(np.array(all_sumE), dtype=torch.float32).unsqueeze(1)  # (N, 1)
    truth_ke_tensor = torch.tensor(all_truth_ke, dtype=torch.float32)
    
    # 体素数据已经在create_voxel_data中进行了归一化
    print("✅ 体素数据已归一化，直接使用")
    voxels_normalized = voxels_tensor
    
    print(f"✅ 能量总和已准备: {sumE_tensor.shape}")
    
    print("🔮 进行模型预测...")
    predictions = []
    
    # 批量预测
    with torch.no_grad():
        for i in tqdm(range(0, len(voxels_normalized), batch_size), desc="Predicting"):
            batch_voxels = voxels_normalized[i:i+batch_size]
            batch_sumE = sumE_tensor[i:i+batch_size]
            batch_pred = model(batch_voxels, batch_sumE)
            predictions.extend(batch_pred.cpu().numpy())
    
    predictions = np.array(predictions)
    
    # 反归一化预测结果
    predictions_denorm = denormalize_energy(predictions)
    
    print(f"📊 预测统计:")
    print(f"  预测范围: {predictions_denorm.min():.2f} - {predictions_denorm.max():.2f} MeV")
    print(f"  真实范围: {truth_ke_tensor.min():.2f} - {truth_ke_tensor.max():.2f} MeV")
    
    # 添加详细的能量分布分析
    print(f"\n🔍 详细分析:")
    energy_bins = [0, 20, 40, 60, 80, 100, 120, 150]
    for i in range(len(energy_bins)-1):
        mask = (truth_ke_tensor >= energy_bins[i]) & (truth_ke_tensor < energy_bins[i+1])
        if mask.sum() > 0:
            true_energies = truth_ke_tensor[mask]
            pred_energies = predictions_denorm[mask]
            print(f"  {energy_bins[i]}-{energy_bins[i+1]}GeV: {mask.sum()} 事件")
            print(f"    真实: {true_energies.mean():.1f}±{true_energies.std():.1f} MeV")
            print(f"    预测: {pred_energies.mean():.1f}±{pred_energies.std():.1f} MeV")
            print(f"    偏差: {(pred_energies.mean() - true_energies.mean()):.1f} MeV")
    
    # 计算评估指标
    mse = np.mean((predictions_denorm - truth_ke_tensor.numpy()) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions_denorm - truth_ke_tensor.numpy()))
    
    print(f"📈 评估指标:")
    print(f"  RMSE: {rmse:.2f} MeV")
    print(f"  MAE: {mae:.2f} MeV")
    
    # 创建输出文件
    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = f"{base_name}_cnn_prediction.root"
    
    print(f"💾 保存结果到: {output_file}")
    create_output_root(input_file, output_file, valid_indices, predictions_denorm, truth_ke_tensor.numpy())
    
    file.Close()
    return output_file

def create_output_root(input_file, output_file, valid_indices, predictions, truth_values):
    """创建包含预测结果的ROOT文件"""
    
    # 打开输入文件
    input_file_obj = ROOT.TFile.Open(input_file, "READ")
    input_tree = input_file_obj.Get("EventTree")
    
    # 创建输出文件
    output_file_obj = ROOT.TFile.Open(output_file, "RECREATE")
    output_tree = input_tree.CloneTree(0)  # 克隆树结构但不复制数据
    
    # 添加新的分支
    predicted_energy = array.array('d', [0])
    truth_energy = array.array('d', [0])
    prediction_error = array.array('d', [0])
    
    output_tree.Branch("PredictedEnergy", predicted_energy, "PredictedEnergy/D")
    output_tree.Branch("TruthEnergy", truth_energy, "TruthEnergy/D")
    output_tree.Branch("PredictionError", prediction_error, "PredictionError/D")
    
    # 复制有效事件
    print("📝 复制事件到输出文件...")
    for i, (idx, pred, truth) in enumerate(tqdm(zip(valid_indices, predictions, truth_values), 
                                               desc="Copying events", total=len(valid_indices))):
        input_tree.GetEntry(idx)
        
        
        # 设置新分支的值
        predicted_energy[0] = pred
        truth_energy[0] = truth
        prediction_error[0] = pred - truth
        # 复制原始数据
        output_tree.Fill()
    
    # 写入并关闭文件
    output_tree.Write()
    output_file_obj.Close()
    input_file_obj.Close()
    
    print(f"✅ 输出文件已保存: {output_file}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='CNN模型推理脚本')
    parser.add_argument('--input', type=str, required=True, help='输入ROOT文件路径')
    parser.add_argument('--model', type=str, default='../output_ihep/best_model.pth', help='Hybrid CNN模型文件路径')
    parser.add_argument('--output', type=str, default=None, help='输出ROOT文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=64, help='批处理大小 (与训练时保持一致)')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    if not os.path.exists(args.model):
        print(f"❌ 模型文件不存在: {args.model}")
        return
    
    
    print("🚀 开始Hybrid CNN模型推理...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 Hybrid CNN模型文件: {args.model}")
    print(f"📊 批处理大小: {args.batch_size}")
    print("=" * 60)
    
    # 加载模型
    model = load_model(args.model)
    if model is None:
        print("❌ 模型加载失败")
        return
    
    # 进行预测
    output_file = process_root_file(
        args.input, model, args.output, args.batch_size
    )
    
    if output_file:
        print(f"\n🎉 推理完成!")
        print(f"📄 输出文件: {output_file}")
    else:
        print(f"\n❌ 推理失败!")

if __name__ == "__main__":
    main()
