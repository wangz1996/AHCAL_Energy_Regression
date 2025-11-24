#!/usr/bin/env python
# coding: utf-8
"""
MLP模型推理脚本：从ROOT文件读取数据，使用训练好的模型进行预测，并保存结果
"""

import torch
import torch.nn as nn
import numpy as np
import ROOT
import array
import os
import argparse
from tqdm import tqdm

class SimpleMLP(nn.Module):
    """3层MLP模型（无残差连接）- 与训练时保持一致"""
    
    def __init__(self, input_size=120, hidden_sizes=[256, 128, 64], dropout=0.456):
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

def denormalize_energy(normalized_E, min_val, max_val):
    """反归一化能量 - 从[0,1]范围反归一化到原始范围"""
    return normalized_E * (max_val - min_val) + min_val

def normalize_energy_sum(sumE_MeV):
    """归一化能量总和到[0,1]范围 - 与训练时保持一致"""
    return sumE_MeV / 2200.0

def load_model_and_ranges(model_path, data_path, hidden_sizes=[256, 128, 64], dropout=0.1):
    """加载模型和数据范围信息"""
    # 自动检测输入维度（根据数据是否有sumE）
    print(f"📁 加载数据文件以检测输入维度和范围信息: {data_path}")
    data = torch.load(data_path, map_location='cpu')
    
    if 'sumE' in data:
        input_size = 121  # E(40) + N(40) + EoN(40) + sumE(1) = 121
        print(f"✅ 检测到sumE字段，使用输入维度: {input_size}")
    else:
        input_size = 120  # E(40) + N(40) + EoN(40) = 120
        print(f"⚠️  未检测到sumE字段，使用输入维度: {input_size}")
    
    print(f"📁 加载模型: {model_path}")
    model = SimpleMLP(input_size=input_size, hidden_sizes=hidden_sizes, dropout=dropout)
    try:
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
    except TypeError:
        # 兼容旧版本PyTorch
        state_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    
    print(f"✅ 模型加载完成 (input_size: {input_size}, hidden_sizes: {hidden_sizes}, dropout: {dropout})")
    
    # 获取数据范围信息
    original_ranges = data.get('original_ranges', {})
    
    if not original_ranges:
        print("⚠️  未找到原始范围信息，使用默认范围")
        original_ranges = {
            'Truth_KE_min': 1217.0,
            'Truth_KE_max': 120000.0
        }
    
    print(f"✅ 数据范围信息:")
    print(f"  Truth_KE: {original_ranges.get('Truth_KE_min', 'N/A')} - {original_ranges.get('Truth_KE_max', 'N/A')}")
    
    return model, original_ranges

def process_root_file(input_file, model, original_ranges, data_file, output_file=None, batch_size=1000):
    """处理ROOT文件，进行预测并保存结果"""
    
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
    all_features = []
    all_truth_ke = []
    valid_indices = []
    
    print("🔄 处理事件数据...")
    for i in tqdm(range(50000), desc="Processing events"):
        tree.GetEntry(i)
        
        # 过滤条件
        # if Truth_KE[0] < 1000. or Truth_KE[0] > 120000.:
        #     continue
        # if Energy[0] < 100.:
        #     continue
        
        # 创建特征
        E = [0.] * 40
        N = [0.] * 40
        EoN = [0.] * 40
        total_energy = 0.0  # 计算总能量沉积
        
        for j in range(Hit_X.size()):
            if Hit_E[j] < 0.5:
                continue
            idx_x = round((Hit_X[j] + 342.551) / 40.3)
            idx_y = round((Hit_Y[j] + 340.557) / 40.3)
            idx_z = round(Hit_Z[j] / 30.)
            N[idx_z] += 1.
            E[idx_z] += Hit_E[j]
            total_energy += Hit_E[j]  # 累加总能量
        
        for j in range(40):
            if N[j] > 0:
                EoN[j] = E[j] / N[j]
            else:
                EoN[j] = 0.
        
        # 合并特征: [E, N, EoN, sumE] -> 121维（如果使用sumE）
        # 先添加sumE，后面会根据模型输入维度决定是否使用
        features = E + N + EoN + [total_energy]  # 121维
        all_features.append(features)
        all_truth_ke.append(Truth_KE[0])
        valid_indices.append(i)
    
    if not all_features:
        print("❌ 没有有效事件")
        file.Close()
        return None
    
    print(f"✅ 有效事件数: {len(all_features):,}")
    
    # 转换为张量
    features_tensor = torch.tensor(all_features, dtype=torch.float32)
    truth_ke_tensor = torch.tensor(all_truth_ke, dtype=torch.float32)
    
    # 归一化特征（使用训练时的归一化参数）
    # 从训练数据中获取归一化参数
    training_data = torch.load(data_file, map_location='cpu')
    original_ranges = training_data.get('original_ranges', {})
    
    # 检查模型输入维度（通过检查特征tensor的列数）
    has_sumE = features_tensor.shape[1] == 121
    
    if original_ranges and 'E_min' in original_ranges:
        # 使用训练数据保存的原始范围进行归一化
        E_min, E_max = original_ranges['E_min'], original_ranges['E_max']
        N_min, N_max = original_ranges['N_min'], original_ranges['N_max']
        EoN_min, EoN_max = original_ranges['EoN_min'], original_ranges['EoN_max']
        
        # 分离特征
        E_features = features_tensor[:, :40]
        N_features = features_tensor[:, 40:80]
        EoN_features = features_tensor[:, 80:120]
        
        # 使用训练数据保存的原始范围进行归一化
        E_norm = E_features / E_max  # 使用与训练时相同的归一化方法: E / 371.3
        N_norm = N_features / N_max  # N / 57.0
        EoN_norm = EoN_features / EoN_max  # EoN / 100.0
        
        if has_sumE:
            # 如果有sumE，归一化总能量
            sumE_features = features_tensor[:, 120:121]
            sumE_norm = normalize_energy_sum(sumE_features)  # sumE / 2200.0
            features_normalized = torch.cat([E_norm, N_norm, EoN_norm, sumE_norm], dim=1)
            print(f"✅ 使用训练数据范围进行归一化（包含sumE）:")
            print(f"  E: / {E_max:.2f}")
            print(f"  N: / {N_max:.2f}")
            print(f"  EoN: / {EoN_max:.2f}")
            print(f"  sumE: / 2200.0")
        else:
            # 如果没有sumE，只使用E, N, EoN
            features_normalized = torch.cat([E_norm, N_norm, EoN_norm], dim=1)
            print(f"✅ 使用训练数据范围进行归一化（不含sumE）:")
            print(f"  E: / {E_max:.2f}")
            print(f"  N: / {N_max:.2f}")
            print(f"  EoN: / {EoN_max:.2f}")
    else:
        # 如果没有训练数据范围，使用当前数据范围
        print("⚠️  未找到训练数据范围，使用当前数据范围")
        if has_sumE:
            # 分离特征并分别归一化
            E_features = features_tensor[:, :40]
            N_features = features_tensor[:, 40:80]
            EoN_features = features_tensor[:, 80:120]
            sumE_features = features_tensor[:, 120:121]
            
            E_norm = (E_features - E_features.min()) / (E_features.max() - E_features.min() + 1e-8)
            N_norm = (N_features - N_features.min()) / (N_features.max() - N_features.min() + 1e-8)
            EoN_norm = (EoN_features - EoN_features.min()) / (EoN_features.max() - EoN_features.min() + 1e-8)
            sumE_norm = normalize_energy_sum(sumE_features)
            features_normalized = torch.cat([E_norm, N_norm, EoN_norm, sumE_norm], dim=1)
        else:
            features_normalized = (features_tensor - features_tensor.min()) / (features_tensor.max() - features_tensor.min() + 1e-8)
    
    print("🔮 进行模型预测...")
    predictions = []
    
    # 批量预测
    with torch.no_grad():
        for i in tqdm(range(0, len(features_normalized), batch_size), desc="Predicting"):
            batch_features = features_normalized[i:i+batch_size]
            batch_pred = model(batch_features)
            predictions.extend(batch_pred.cpu().numpy())
    
    predictions = np.array(predictions)
    
    # 反归一化预测结果
    truth_ke_min = original_ranges.get('Truth_KE_min', truth_ke_tensor.min().item())
    truth_ke_max = original_ranges.get('Truth_KE_max', truth_ke_tensor.max().item())
    
    # 预测结果反归一化
    predictions_denorm = denormalize_energy(predictions, truth_ke_min, truth_ke_max)
    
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
        output_file = f"{base_name}_mlp_prediction.root"
    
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
    parser = argparse.ArgumentParser(description='MLP模型推理脚本')
    parser.add_argument('--input', type=str, required=True, help='输入ROOT文件路径')
    parser.add_argument('--model', type=str, default='../output_pt_mlp/best_model.pth', help='模型文件路径')
    parser.add_argument('--data', type=str, default='../mlp.pt', help='训练数据文件路径（用于获取归一化参数）')
    parser.add_argument('--output', type=str, default=None, help='输出ROOT文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=1000, help='批处理大小')
    parser.add_argument('--hidden_sizes', type=int, nargs='+', default=[256, 128, 64], 
                       help='隐藏层大小（默认3层：256->128->64，需与训练时保持一致）')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout率（需与训练时保持一致）')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    if not os.path.exists(args.model):
        print(f"❌ 模型文件不存在: {args.model}")
        return
    
    if not os.path.exists(args.data):
        print(f"❌ 数据文件不存在: {args.data}")
        return
    
    print("🚀 开始MLP模型推理...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 模型文件: {args.model}")
    print(f"📊 数据文件: {args.data}")
    print(f"🔧 模型参数: hidden_sizes={args.hidden_sizes}, dropout={args.dropout}")
    print("=" * 60)
    
    # 加载模型和数据范围
    model, original_ranges = load_model_and_ranges(
        args.model, args.data, 
        hidden_sizes=args.hidden_sizes, 
        dropout=args.dropout
    )
    
    # 进行预测
    output_file = process_root_file(
        args.input, model, original_ranges, args.data,
        args.output, args.batch_size
    )
    
    if output_file:
        print(f"\n🎉 推理完成!")
        print(f"📄 输出文件: {output_file}")
    else:
        print(f"\n❌ 推理失败!")

if __name__ == "__main__":
    main()
