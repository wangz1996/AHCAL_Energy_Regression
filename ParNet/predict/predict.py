#!/usr/bin/env python
# coding: utf-8
"""
ParNet (ParticleNet) 模型推理脚本：从ROOT文件读取数据，使用训练好的ParNet模型进行预测，并保存结果
ParNet是基于图神经网络的粒子重建模型，使用EdgeConv层处理粒子hit数据
"""

import torch
from torch_geometric.data import Data
import torch.nn as nn
import numpy as np
import ROOT
import array
from torch_cluster import knn_graph
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import MessagePassing, EdgeConv
import os
import argparse
import torch.nn.functional as F
from tqdm import tqdm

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
def create_model(node_feat_size=4, num_classes=1, depth=3, dropout=0.):
    """创建ParNet (ParticleNet) 模型"""
    print(f"🏗️  创建ParNet模型...")
    model_kwargs = {
        "node_feat_size": node_feat_size,
        "num_classes": num_classes,
        "depth": depth,
        "dropout": dropout,
    }
    model = ParticleNet(**model_kwargs)
    print(f"✅ ParNet模型创建完成 - 节点特征维度: {node_feat_size} (Z坐标 + 能量 + 击中数 + E/N), EdgeConv深度: {depth}, Dropout: {dropout}")
    return model

def denormalize_energy(normalized_energy):
    """反归一化目标能量 - 与train.py保持一致"""
    return normalized_energy * (120000.0 - 1000.0) + 1000.0

def load_model_and_ranges(model_path, device='cpu'):
    """加载ParNet模型 - 与train.py保持一致"""
    print(f"📁 加载ParNet模型: {model_path}")
    model = create_model(4, 1, depth=3, dropout=0.05)  # 4个特征维度（Z坐标、能量、击中数、E/N），1个输出，depth=3，dropout=0.05（与train.py一致）
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"✅ ParNet模型加载完成，模型设置为评估模式，移动到 {device}")
    
    return model

def normalize_coordinate(coord, coord_type):
    """坐标归一化到[0,1]范围"""
    if coord_type == 'X':
        # X坐标范围: -342.551 到 +342.551
        return (coord + 342.551) / (342.551 * 2)
    elif coord_type == 'Y':
        # Y坐标范围: -340.557 到 +340.557
        return (coord + 340.557) / (340.557 * 2)
    elif coord_type == 'Z':
        # Z坐标范围: 0 到 1200 (40层 * 30mm)
        return coord / 1200.0
    else:
        return coord

def normalize_layer_energy(layer_energy):
    """每层能量归一化到[0,1]范围 - 与gen.py保持一致"""
    # 使用实际数据范围: 0.0 - 371.3 MeV
    return (layer_energy - 0.0) / (371.3 - 0.0)

def normalize_layer_hit_count(layer_hit_count):
    """每层击中数归一化到[0,1]范围 - 与gen.py保持一致"""
    # 使用实际数据范围: 0 - 57 hits
    max_hits = 57.0
    normalized = layer_hit_count / max_hits
    return np.clip(normalized, 0.0, 1.0)

def normalize_e_over_n(e_over_n):
    """E/N（能量/击中数）归一化到[0,1]范围 - 与gen.py保持一致"""
    # 使用实际数据范围: 0.0 - 100.4 MeV/hit
    max_e_over_n = 100.4
    normalized = e_over_n / max_e_over_n
    return np.clip(normalized, 0.0, 1.0)

def process_root_file(input_file, model, output_file=None, batch_size=1000, device='cpu', k=5):
    """处理ROOT文件，进行预测并保存结果 - 按照train.py和gen.py的layer level格式"""
    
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
    print(f"📊 总事件数: {n_entries:,}")
    
    # 处理数据 - 按照layer聚合，每个事件固定40个点
    valid_indices = []
    data = []
    print("🔄 处理事件数据（layer level格式）...")
    
    for i in tqdm(range(100000), desc="Processing events"):
        tree.GetEntry(i)
        
        # 过滤低能击中并按照layer聚合
        # 定义40层，每层30mm，Z坐标范围0-1200mm
        n_layers = 40
        layer_thickness = 30.0  # mm
        layer_energy = np.zeros(n_layers)  # 每层的总能量
        layer_z = np.zeros(n_layers)  # 每层的平均Z坐标
        
        # 统计每层的hits和能量
        layer_hit_count = np.zeros(n_layers)
        
        for j in range(Hit_Z.size()):
            if Hit_E[j] >= 0.5:  # 能量阈值
                z = Hit_Z[j]
                e = Hit_E[j]
                
                # 计算属于哪一层 (layer index: 0-39)
                layer_idx = int(z / layer_thickness)
                if layer_idx >= n_layers:
                    layer_idx = n_layers - 1
                elif layer_idx < 0:
                    layer_idx = 0
                
                # 累加该层的能量和Z坐标
                layer_energy[layer_idx] += e
                layer_z[layer_idx] += z
                layer_hit_count[layer_idx] += 1
        
        # 计算每层的平均Z坐标
        for layer_idx in range(n_layers):
            if layer_hit_count[layer_idx] > 0:
                layer_z[layer_idx] /= layer_hit_count[layer_idx]
            else:
                # 如果该层没有hits，使用该层的中心Z坐标
                layer_z[layer_idx] = (layer_idx + 0.5) * layer_thickness
        
        # 计算 E/N (能量/击中数)，处理除零情况
        e_over_n = np.zeros(n_layers)
        for layer_idx in range(n_layers):
            if layer_hit_count[layer_idx] > 0:
                e_over_n[layer_idx] = layer_energy[layer_idx] / layer_hit_count[layer_idx]
            else:
                e_over_n[layer_idx] = 0.0  # 如果没有hits，E/N为0
        
        # 归一化Z坐标到[0,1]范围
        z_norm = normalize_coordinate(layer_z, 'Z')
        
        # 归一化每层的能量（使用训练时的范围）
        e_norm = normalize_layer_energy(layer_energy)
        
        # 归一化每层的击中数
        hit_count_norm = normalize_layer_hit_count(layer_hit_count)
        
        # 归一化 E/N
        e_over_n_norm = normalize_e_over_n(e_over_n)
        
        # 创建PyTorch Geometric Data对象，每个事件固定40个点，每个点4个特征：Z坐标、能量、击中数、E/N
        data.append(Data(
            x=torch.stack([
                torch.tensor(z_norm, dtype=torch.float32).view(-1, 1),        # Z坐标（归一化）
                torch.tensor(e_norm, dtype=torch.float32).view(-1, 1),       # 能量（归一化）
                torch.tensor(hit_count_norm, dtype=torch.float32).view(-1, 1), # 击中数（归一化）
                torch.tensor(e_over_n_norm, dtype=torch.float32).view(-1, 1)  # E/N（归一化）
            ], dim=1)
        ))
        valid_indices.append(i)
    
    print(f"✅ 处理完成，有效事件: {len(data):,}")
    print("🔮 进行ParNet模型预测...")
    predictions = []
    
    # ParNet批量预测：使用k-NN图构建和EdgeConv层
    model.to(device)
    with torch.no_grad():
        for i in tqdm(range(0, len(data), batch_size), desc="Predicting"):
            # 获取当前批次的数据
            batch_data = data[i:i+batch_size]
            
            # 使用DataLoader创建批次
            from torch_geometric.loader import DataLoader
            batch_loader = DataLoader(batch_data, batch_size=len(batch_data), shuffle=False)
            batch = next(iter(batch_loader))
            batch = batch.to(device)
            
            # ParNet图构建：使用k-NN算法构建图结构，只使用z坐标计算距离
            x_flat = batch.x.view(batch.x.size(0), -1)
            # 只使用z坐标（第一个特征）计算KNN图距离，与train.py保持一致
            edge_index = knn_graph(x_flat[:, 0:1], k=k, batch=batch.batch)
            
            # ParNet批量预测：通过EdgeConv层处理图结构
            batch_pred = model(x_flat, edge_index, batch.batch)
            
            # 将预测结果添加到列表中
            predictions.extend(batch_pred.cpu().numpy())
    
    predictions = np.array(predictions)
    
    # 预测结果反归一化（与train.py保持一致）
    predictions_denorm = denormalize_energy(predictions.flatten())
    
    # 创建输出文件
    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = f"{base_name}_parnet_prediction.root"
    
    print(f"💾 保存结果到: {output_file}")
    print(f"预测事件数: {len(valid_indices):,}")
    create_output_root(input_file, output_file, valid_indices, predictions_denorm, tree)
    
    file.Close()
    return output_file

def create_output_root(input_file, output_file, valid_indices, predictions, input_tree):
    """创建包含预测结果的ROOT文件"""
    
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
    
    # 设置Truth_KE分支地址（如果存在）
    Truth_KE = array.array('d', [0])
    if input_tree.GetBranch("ParticleKinEnergy"):
        input_tree.SetBranchAddress("ParticleKinEnergy", Truth_KE)
    
    # 复制有效事件
    print("📝 复制事件到输出文件...")
    print(f"有效事件数: {len(valid_indices)}, 预测结果数: {len(predictions)}")
    
    for idx, pred in tqdm(zip(valid_indices, predictions), 
                          desc="Copying events", total=len(valid_indices)):
        input_tree.GetEntry(idx)
        
        # 设置新分支的值
        predicted_energy[0] = pred
        truth_energy[0] = Truth_KE[0] if input_tree.GetBranch("ParticleKinEnergy") else 0.0
        prediction_error[0] = abs(predicted_energy[0] - truth_energy[0])
        
        # 复制原始数据
        output_tree.Fill()
    
    # 写入并关闭文件
    output_tree.Write()
    output_file_obj.Close()
    
    print(f"✅ 输出文件已保存: {output_file}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='ParNet (ParticleNet) 模型推理脚本 - Layer Level格式')
    parser.add_argument('--input', type=str, required=True, help='输入ROOT文件路径')
    parser.add_argument('--model', type=str, default='../output_parnet/best_model.pth', help='ParNet模型文件路径')
    parser.add_argument('--output', type=str, default=None, help='输出ROOT文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=1000, help='批处理大小')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    parser.add_argument('--k', type=int, default=5, help='KNN图的K值（与train.py保持一致）')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    if not os.path.exists(args.model):
        print(f"❌ ParNet模型文件不存在: {args.model}")
        return
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"💻 使用设备: {device}")
    
    print("🚀 开始ParNet模型推理（Layer Level格式）...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 ParNet模型文件: {args.model}")
    print(f"📦 批处理大小: {args.batch_size}")
    print(f"📊 数据格式: 每个事件40个点（40层），每个点4个特征（Z坐标 + 能量 + 击中数 + E/N）")
    print(f"📊 归一化范围:")
    print(f"   - Z坐标: 0 - 1200 mm")
    print(f"   - 层能量: 0 - 371.3 MeV")
    print(f"   - 击中数: 0 - 57 hits")
    print(f"   - E/N: 0 - 100.4 MeV/hit")
    print(f"🔧 KNN图K值: {args.k} (只使用z坐标计算距离)")
    print("=" * 60)
    
    # 加载ParNet模型
    model = load_model_and_ranges(args.model, device)
    
    # 进行预测
    output_file = process_root_file(
        args.input, model,
        args.output, args.batch_size, device, args.k
    )
    
    if output_file:
        print(f"\n🎉 ParNet推理完成!")
        print(f"📄 输出文件: {output_file}")
    else:
        print(f"\n❌ ParNet推理失败!")

if __name__ == "__main__":
    main()
