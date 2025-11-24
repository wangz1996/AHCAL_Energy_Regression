#!/usr/bin/env python
# coding: utf-8
"""
1D CNN模型推理脚本：从ROOT文件读取数据，使用训练好的1D CNN模型进行预测，并保存结果
"""

import torch
import torch.nn as nn
import numpy as np
import ROOT
import array
import os
import argparse
from tqdm import tqdm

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
    """基于ResNet的1D CNN模型 - 与train.py中的CNN1D结构完全一致"""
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

def denormalize_energy(E_norm):
    """能量反归一化 - 从0-1范围恢复到1000-120000范围"""
    return E_norm * (120000.0 - 1000.0) + 1000.0

def normalize_layer_e(E):
    """层能量归一化"""
    return E / 371.3

def normalize_layer_n(N):
    """层击中数归一化"""
    return N / 57

def normalize_layer_etn(R):
    """层E/N归一化"""
    return R / 100.0

def create_layer_features(Hit_Z, Hit_E):
    """从击中数据创建layer-level特征 - 与gen.py保持一致"""
    # 初始化40层的特征
    E = [0.] * 40
    N = [0.] * 40
    EtN = [0.] * 40
    
    # 统计每层的能量和击中数
    for j in range(Hit_E.size()):
        if Hit_E[j] < 0.5:  # 能量阈值
            continue
        idx_z = round(Hit_Z[j] / 30.)  # Z坐标转换为层索引
        if 0 <= idx_z < 40:
            E[idx_z] += Hit_E[j]
            N[idx_z] += 1
    
    # 计算E/N
    for j in range(40):
        if N[j] > 0:
            EtN[j] = E[j] / N[j]
        else:
            EtN[j] = 0.
    
    # 归一化
    E_normalized = normalize_layer_e(np.array(E))
    N_normalized = normalize_layer_n(np.array(N))
    EtN_normalized = normalize_layer_etn(np.array(EtN))
    
    # 拼接成120维特征向量
    features = np.concatenate([E_normalized, N_normalized, EtN_normalized])
    
    return features

def load_model(model_path, device='cpu'):
    """加载1D CNN模型"""
    print(f"📁 加载模型: {model_path}")
    
    # 尝试加载模型权重 - 使用weights_only=True避免警告
    try:
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        except TypeError:
            # 旧版本PyTorch不支持weights_only参数
            checkpoint = torch.load(model_path, map_location=device)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None
    
    # 创建模型
    model = CNN1D()
    
    # 加载权重 - 处理不同的checkpoint格式
    try:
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
        
        model.eval()
        model.to(device)
    except Exception as e:
        print(f"❌ 权重加载失败: {e}")
        return None
    
    print(f"✅ 模型加载完成")
    print(f"  模型结构: ResNet1D(filter_list=[64,64,64,128], units=[2,2,2]) + FC(512, dropout=0.3) + Linear(1)")
    print(f"  输入维度: 120 (40层能量 + 40层击中数 + 40层E/N)")
    print(f"  模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    return model

def process_root_file(input_file, model, output_file=None, batch_size=1000, device='cpu', max_events=None):
    """处理ROOT文件，进行预测并保存结果"""
    
    print(f"📁 读取ROOT文件: {input_file}")
    file = ROOT.TFile.Open(input_file, "READ")
    tree = file.Get("EventTree")
    
    # 设置分支地址
    Hit_Z = ROOT.std.vector('double')()
    Hit_E = ROOT.std.vector('double')()
    Energy = array.array('d', [0])
    Truth_KE = array.array('d', [0])
    
    tree.SetBranchAddress("Hit_Z", Hit_Z)
    tree.SetBranchAddress("Hit_Energy", Hit_E)
    tree.SetBranchAddress("Energy_HCAL", Energy)
    tree.SetBranchAddress("ParticleKinEnergy", Truth_KE)
    
    n_entries = tree.GetEntries()
    if max_events is not None:
        n_entries = min(n_entries, max_events)
    print(f"📊 总事件数: {n_entries:,}")
    
    # 处理数据
    all_features = []
    all_truth_ke = []
    valid_indices = []
    
    print("🔄 处理事件数据（提取layer-level特征）...")
    for i in tqdm(range(100000), desc="Processing events"):
        tree.GetEntry(i)
        
        # 创建layer-level特征
        features = create_layer_features(Hit_Z, Hit_E)
        
        all_features.append(features)
        all_truth_ke.append(Truth_KE[0])
        valid_indices.append(i)
    
    if not all_features:
        print("❌ 没有有效事件")
        file.Close()
        return None
    
    print(f"✅ 有效事件数: {len(all_features):,}")
    
    # 转换为张量
    features_tensor = torch.tensor(np.array(all_features), dtype=torch.float32)
    truth_ke_tensor = torch.tensor(all_truth_ke, dtype=torch.float32)
    
    print(f"✅ 特征数据已归一化，形状: {features_tensor.shape}")
    
    # 移动到设备
    features_tensor = features_tensor.to(device)
    
    print("🔮 进行模型预测...")
    predictions = []
    
    # 批量预测
    with torch.no_grad():
        for i in tqdm(range(0, len(features_tensor), batch_size), desc="Predicting"):
            batch_features = features_tensor[i:i+batch_size]
            batch_pred = model(batch_features)
            predictions.extend(batch_pred.cpu().numpy())
    
    predictions = np.array(predictions).flatten()
    
    # 反归一化预测结果
    predictions_denorm = denormalize_energy(predictions)
    
    print(f"📊 预测统计:")
    print(f"  预测范围: {predictions_denorm.min():.2f} - {predictions_denorm.max():.2f} MeV")
    print(f"  真实范围: {truth_ke_tensor.min():.2f} - {truth_ke_tensor.max():.2f} MeV")
    
    # 添加详细的能量分布分析
    print(f"\n🔍 详细分析:")
    energy_bins = [0, 20000, 40000, 60000, 80000, 100000, 120000]  # MeV单位
    for i in range(len(energy_bins)-1):
        mask = (truth_ke_tensor >= energy_bins[i]) & (truth_ke_tensor < energy_bins[i+1])
        if mask.sum() > 0:
            true_energies = truth_ke_tensor[mask]
            pred_energies = predictions_denorm[mask]
            print(f"  {energy_bins[i]/1000:.0f}-{energy_bins[i+1]/1000:.0f}GeV: {mask.sum()} 事件")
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
        output_file = f"{base_name}_1dcnn_prediction.root"
    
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
    parser = argparse.ArgumentParser(description='1D CNN模型推理脚本')
    parser.add_argument('--input', type=str, required=True, help='输入ROOT文件路径')
    parser.add_argument('--model', type=str, default='../output_1dcnn/best_model.pth', help='模型文件路径')
    parser.add_argument('--output', type=str, default=None, help='输出ROOT文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=1000, help='批处理大小')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='设备类型')
    parser.add_argument('--max_events', type=int, default=None, help='最大处理事件数（可选，用于测试）')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    if not os.path.exists(args.model):
        print(f"❌ 模型文件不存在: {args.model}")
        return
    
    # 设备选择
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA不可用，使用CPU")
        device = 'cpu'
    else:
        device = args.device
    
    print("🚀 开始1D CNN模型推理...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 模型文件: {args.model}")
    print(f"📊 批处理大小: {args.batch_size}")
    print(f"🖥️  设备: {device}")
    if args.max_events:
        print(f"📊 最大事件数: {args.max_events}")
    print("=" * 60)
    
    # 加载模型
    model = load_model(args.model, device=device)
    if model is None:
        print("❌ 模型加载失败")
        return
    
    # 进行预测
    output_file = process_root_file(
        args.input, model, args.output, args.batch_size, device=device, max_events=args.max_events
    )
    
    if output_file:
        print(f"\n🎉 推理完成!")
        print(f"📄 输出文件: {output_file}")
    else:
        print(f"\n❌ 推理失败!")

if __name__ == "__main__":
    main()
