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
    """标准MLP模型（无Skip Connection）- 与train.py保持一致
    输入：12960维特征向量
    层级结构：逐步降维，合理设计每层大小
    """
    
    def __init__(self, input_size=12960, hidden_sizes=None, dropout=0.3, use_skip=False):
        super().__init__()
        
        self.input_size = input_size
        
        # 如果没有指定hidden_sizes，使用默认的合理结构
        if hidden_sizes is None:
            # 从12960逐步降维：12960 -> 2048 -> 1024 -> 512 -> 256 -> 128 -> 1
            hidden_sizes = [2048, 1024, 512, 256, 128]
        
        self.hidden_sizes = hidden_sizes
        
        # 构建网络层
        layers = []
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_sizes):
            # 线性层
            layers.append(nn.Linear(prev_size, hidden_size))
            # Batch Normalization（可选，有助于训练稳定性）
            layers.append(nn.BatchNorm1d(hidden_size))
            # 激活函数
            layers.append(nn.ReLU())
            # Dropout
            layers.append(nn.Dropout(dropout))
            
            prev_size = hidden_size
        
        # 输出层（无激活函数，无Dropout）
        self.features = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_size, 1)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 使用Xavier初始化
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # 特征提取
        features = self.features(x)
        # 输出层
        output = self.output_layer(features)
        return output.squeeze(-1)

def denormalize_energy(normalized_E, min_val=1000., max_val=120000.):
    """反归一化能量 - 从[0,1]范围反归一化到原始范围"""
    return normalized_E * (max_val - min_val) + min_val

def load_model_and_ranges(model_path, data_path=None, hidden_sizes=None, dropout=0.3, use_skip=False, device='cpu'):
    """加载模型和数据范围信息 - 与 train.py 保持一致
    自动检测模型结构（通过state_dict中的层名称）
    
    Args:
        device: 设备 ('cpu' 或 'cuda')
    """
    print(f"📁 加载模型: {model_path}")
    
    # 加载模型权重
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None, None
    
    # 自动检测模型结构
    input_size = 12960  # 默认值
    
    # 检测hidden_sizes：通过查找features.0.weight, features.4.weight等
    detected_hidden_sizes = None
    has_batchnorm = False
    has_skip = False
    
    if 'features.0.weight' in state_dict:
        # 新模型结构（使用Sequential: Linear -> BatchNorm -> ReLU -> Dropout）
        detected_hidden_sizes = []
        i = 0
        while f'features.{i}.weight' in state_dict:
            weight = state_dict[f'features.{i}.weight']
            if len(weight.shape) == 2:  # Linear层
                if i == 0:
                    # 第一层：检测输入维度
                    input_size = weight.shape[1]
                detected_hidden_sizes.append(weight.shape[0])
            # 检查是否有BatchNorm（在Linear层之后，索引i+1）
            if f'features.{i+1}.weight' in state_dict:
                bn_weight = state_dict[f'features.{i+1}.weight']
                if len(bn_weight.shape) == 1:  # BatchNorm的weight是1D
                    has_batchnorm = True
            i += 4  # 跳过BatchNorm, ReLU, Dropout
    elif 'layers.0.weight' in state_dict:
        # 旧模型结构（使用ModuleList，无BatchNorm）
        detected_hidden_sizes = []
        i = 0
        while f'layers.{i}.weight' in state_dict:
            weight = state_dict[f'layers.{i}.weight']
            if i == 0:
                input_size = weight.shape[1]
            detected_hidden_sizes.append(weight.shape[0])
            i += 1
    
    # 检测是否有skip connection
    has_skip = 'input_skip.weight' in state_dict or any('skip_projections' in key for key in state_dict.keys())
    
    # 使用检测到的值或用户提供的值
    if detected_hidden_sizes:
        print(f"🔍 自动检测到模型结构:")
        print(f"  输入维度: {input_size}")
        print(f"  隐藏层: {detected_hidden_sizes}")
        print(f"  有BatchNorm: {has_batchnorm}")
        print(f"  有Skip Connection: {has_skip}")
        hidden_sizes = detected_hidden_sizes
        use_skip = has_skip
    else:
        # 使用用户提供的参数或默认值
        if hidden_sizes is None:
            hidden_sizes = [2048, 1024, 512, 256, 128]
        print(f"📊 使用指定/默认模型结构:")
        print(f"  输入维度: {input_size}")
        print(f"  隐藏层: {hidden_sizes}")
        print(f"  Skip Connection: {use_skip}")
    
    # 创建模型
    model = SimpleMLP(
        input_size=input_size, 
        hidden_sizes=hidden_sizes, 
        dropout=dropout, 
        use_skip=use_skip
    )
    
    # 加载权重
    try:
        model.load_state_dict(state_dict)
        model.eval()
        # 将模型移动到指定设备
        model = model.to(device)
    except Exception as e:
        print(f"❌ 权重加载失败: {e}")
        print(f"   尝试兼容旧模型结构...")
        # 如果失败，可能是旧模型结构，尝试兼容处理
        return None, None
    
    print(f"✅ 模型加载完成并移动到 {device}")
    print(f"  总参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, input_size

def process_root_file(input_file, model, input_size, output_file=None, batch_size=1000, device='cpu'):
    """处理ROOT文件，进行预测并保存结果
    
    Args:
        device: 设备 ('cpu' 或 'cuda')
    """
    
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
    print(f"📊 模型输入维度: {input_size}")
    
    # 处理数据
    all_features = []
    all_truth_ke = []
    valid_indices = []
    
    print("🔄 处理事件数据...")
    for i in tqdm(range(50000), desc="Processing events"):
        tree.GetEntry(i)
        

        NZ, NX, NY = 40, 18, 18
        TOTAL_CELLS = NZ * NX * NY  # 12960
            
        # 初始化 40×18×18 的网格，每个cell存储归一化后的能量
        event_grid = np.zeros((NZ, NX, NY), dtype=np.float32)
            
        # Hit能量归一化范围（与训练时一致）
        HIT_E_MIN = 0.5
        HIT_E_MAX = 240.0
            
            # 填充每个hit的能量到对应的cell
        for j in range(Hit_X.size()):
            # 归一化每个hit的能量（使用固定范围 0.5-240）
            hit_energy = Hit_E[j]
            if hit_energy < HIT_E_MIN:
                # 小于0.5的hit当成0（不累加）
                normalized_hit_energy = 0.0
            else:
                # 归一化到 [0, 1] 范围
                normalized_hit_energy = (hit_energy - HIT_E_MIN) / (HIT_E_MAX - HIT_E_MIN)
                # 限制在 [0, 1] 范围内
                normalized_hit_energy = max(0.0, min(1.0, normalized_hit_energy))
                
            # 如果归一化后为0，跳过（不累加）
            if normalized_hit_energy == 0.0:
                continue
                
                # 计算cell索引
            idx_x = int(round((Hit_X[j] + 342.551) / 40.3))
            idx_y = int(round((Hit_Y[j] + 340.557) / 40.3))
            idx_z = int(round(Hit_Z[j] / 30.))
                
            # 检查索引范围并限制在有效范围内
            idx_x = max(0, min(NX - 1, idx_x))
            idx_y = max(0, min(NY - 1, idx_y))
            idx_z = max(0, min(NZ - 1, idx_z))
                
            # 累加归一化后的能量到对应的cell（如果多个hit在同一个cell，能量会累加）
            event_grid[idx_z, idx_x, idx_y] = normalized_hit_energy
            
            # 展平为 12960×1 的向量
        all_features.append(event_grid.flatten())  # shape: (12960,)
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
    
    # 归一化特征：每个hit已经在处理时归一化了，features_tensor已经是归一化后的值
    # 不需要再次归一化
    features_normalized = features_tensor
    
    print("🔮 进行模型预测...")
    print(f"   使用设备: {device}")
    predictions = []
    
    # 批量预测
    with torch.no_grad():
        for i in tqdm(range(0, len(features_normalized), batch_size), desc="Predicting"):
            batch_features = features_normalized[i:i+batch_size]
            # 将数据移动到设备
            batch_features = batch_features.to(device)
            # 验证批次形状
            if i == 0:
                print(f"  第一个批次形状: {batch_features.shape} (应该是 (batch_size, {TOTAL_CELLS}))")
            batch_pred = model(batch_features)
            # 将结果移回CPU并转换为numpy
            predictions.extend(batch_pred.cpu().numpy())
    
    predictions = np.array(predictions)
    
    truth_ke_min = 1000.0
    truth_ke_max = 120000.0
    
    # 预测结果反归一化
    predictions_denorm = denormalize_energy(predictions, truth_ke_min, truth_ke_max)
    
    # 创建输出文件
    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = f"{base_name}_mlp_prediction.root"
    
    print(f"💾 保存结果到: {output_file}")
    create_output_root(input_file, output_file, valid_indices, predictions_denorm, all_truth_ke)
    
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
    parser.add_argument('--model', type=str, default='../output_ihep/best_model.pth', help='模型文件路径')
    parser.add_argument('--output', type=str, default=None, help='输出ROOT文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=1000, help='批处理大小')
    parser.add_argument('--hidden_sizes', type=int, nargs='+', default=None, 
                       help='隐藏层大小（默认: [2048, 1024, 512, 256, 128]，会自动检测）')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout率（默认0.3，会自动检测）')
    parser.add_argument('--device', type=str, default='cuda', 
                       help='设备 (cuda/cpu，默认cuda，如果CUDA不可用则自动使用cpu)')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    if not os.path.exists(args.model):
        print(f"❌ 模型文件不存在: {args.model}")
        return
    
    # 设置设备
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"💻 使用设备: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device('cpu')
        if args.device == 'cuda':
            print(f"⚠️  CUDA不可用，使用CPU")
        else:
            print(f"💻 使用设备: CPU")
    
    print("🚀 开始MLP模型推理...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 模型文件: {args.model}")
    if args.hidden_sizes:
        print(f"🔧 指定隐藏层: {args.hidden_sizes}")
    else:
        print(f"🔧 隐藏层: 自动检测")
    print("=" * 60)
    
    # 加载模型（自动检测结构）
    model, input_size = load_model_and_ranges(
        args.model, 
        data_path=None,  # 不再需要数据文件，模型结构会自动检测
        hidden_sizes=args.hidden_sizes, 
        dropout=args.dropout, 
        use_skip=False,  # 新模型不使用skip connection
        device=device
    )
    
    if model is None:
        print("❌ 模型加载失败")
        return
    
    # 进行预测
    output_file = process_root_file(
        args.input, model, input_size,
        args.output, args.batch_size, device
    )
    
    if output_file:
        print(f"\n🎉 推理完成!")
        print(f"📄 输出文件: {output_file}")
    else:
        print(f"\n❌ 推理失败!")

if __name__ == "__main__":
    main()
