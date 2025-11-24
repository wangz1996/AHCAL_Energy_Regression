#!/usr/bin/env python
# coding: utf-8
"""
多模型推理脚本：从ROOT文件读取数据，使用MLP、CNN、ParNet三个模型进行预测，并保存结果
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import ROOT
import array
import os
import argparse
from tqdm import tqdm
from torch_geometric.data import Data
from torch_cluster import knn_graph
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import EdgeConv

class SimpleMLP(nn.Module):
    """简单的MLP模型（无Skip Connection）- 与训练时保持一致"""
    
    def __init__(self, input_size=120, hidden_sizes=[1024, 512, 256], dropout=0.3):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        
        # 存储每一层的模块
        self.layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_sizes):
            # 主路径：Linear层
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
        
        # 逐层处理
        for i in range(len(self.layers)):
            # 主路径
            current = self.layers[i](current)
            
            # 激活函数和Dropout
            current = self.activations[i](current)
            current = self.dropouts[i](current)
        
        # 输出层
        output = self.output_layer(current)
        
        return output.squeeze(-1)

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
        depth=3,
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

    def forward(self, x, edge_index, batch=None):
        out = self.edge_conv_block(x, edge_index)
        x = torch.cat((out, x), dim=1)  # concatenating with latent features i.e. skip connections per EdgeConvBlock

        if batch is None:
            x = x.sum(axis=0)
        else:
            x = global_mean_pool(x, batch)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x

class CNN1D(nn.Module):
    """1D CNN模型 - 与train.py中的CNN1D结构完全一致"""
    
    def __init__(self):
        super(CNN1D, self).__init__()
        # 输入: (batch, 120) -> (batch, 1, 120) - 1个通道，长度为120的序列
        self.conv1 = nn.Conv1d(1, 64, 7, padding=3)  # 输出: (batch, 64, 120)
        self.pool1 = nn.MaxPool1d(2, 2)  # 输出: (batch, 64, 60)
        self.conv2 = nn.Conv1d(64, 128, 7, padding=3)  # 输出: (batch, 128, 60)
        self.pool2 = nn.MaxPool1d(2, 2)  # 输出: (batch, 128, 30)
        self.fc1 = nn.Linear(128 * 30, 1)  # 128 * 30 = 3840
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        # 输入 x 形状: (batch, 120) -> 转换为 (batch, 1, 120) 供 Conv1d 使用
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 120) -> (batch, 1, 120)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.view(x.size(0), -1)  # (batch, 128*30) = (batch, 3840)
        x = self.dropout(x)
        x = self.fc1(x)
        return x

def denormalize_energy(normalized_E, min_val, max_val):
    """反归一化能量 - 从[0,1]范围反归一化到原始范围"""
    return normalized_E * (max_val - min_val) + min_val

def normalize_layer_e(E):
    """层能量归一化 - 与gen.py保持一致"""
    return E / 371.3

def normalize_layer_n(N):
    """层击中数归一化 - 与gen.py保持一致"""
    return N / 57.0

def normalize_layer_etn(R):
    """层E/N归一化 - 与ParNet/predict/predict.py保持一致"""
    return R / 100.0

def normalize_coordinate(coord, coord_type):
    """坐标归一化到[0,1]范围 - 与ParNet/predict/predict.py保持一致"""
    if coord_type == 'Z':
        # Z坐标范围: 0 到 1200 (40层 * 30mm)
        return coord / 1200.0
    else:
        return coord

def normalize_layer_energy(layer_energy):
    """每层能量归一化到[0,1]范围 - 与ParNet/predict/predict.py保持一致"""
    return layer_energy / 371.3

def normalize_layer_hit_count(layer_hit_count):
    """每层击中数归一化到[0,1]范围 - 与ParNet/predict/predict.py保持一致"""
    return layer_hit_count / 57.0

def normalize_e_over_n(e_over_n):
    """E/N（能量/击中数）归一化到[0,1]范围 - 与ParNet/predict/predict.py保持一致"""
    max_e_over_n = 100.4
    normalized = e_over_n / max_e_over_n
    return np.clip(normalized, 0.0, 1.0)

def load_mlp_model(model_path, hidden_sizes=[1024, 512, 256], dropout=0.3, device='cpu'):
    """加载MLP模型"""
    print(f"📁 加载MLP模型: {model_path}")
    model = SimpleMLP(input_size=120, hidden_sizes=hidden_sizes, dropout=dropout)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    print(f"✅ MLP模型加载完成 (hidden_sizes: {hidden_sizes}, dropout: {dropout}, device: {device})")
    
    return model

def create_parnet_model(node_feat_size=4, num_classes=1, depth=3, dropout=0.05):
    """创建ParNet (ParticleNet) 模型 - 与ParNet/predict/predict.py保持一致"""
    model_kwargs = {
        "node_feat_size": node_feat_size,
        "num_classes": num_classes,
        "depth": depth,
        "dropout": dropout,
    }
    model = ParticleNet(**model_kwargs)
    return model

def load_parnet_model(model_path, device='cpu'):
    """加载ParNet模型 - 与ParNet/predict/predict.py保持一致"""
    print(f"📁 加载ParNet模型: {model_path}")
    # 使用固定参数：4个特征维度（Z坐标、能量、击中数、E/N），1个输出，depth=3，dropout=0.05（与train.py一致）
    model = create_parnet_model(4, 1, depth=3, dropout=0.05)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print(f"✅ ParNet模型加载完成，模型设置为评估模式，移动到 {device}")
    
    return model

def load_1dcnn_model(model_path, device='cpu'):
    """加载1DCNN模型"""
    print(f"📁 加载1DCNN模型: {model_path}")
    
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except Exception as e:
        print(f"❌ 1DCNN模型加载失败: {e}")
        return None
    
    model = CNN1D()
    
    try:
        model.load_state_dict(state_dict)
        model.eval()
        model.to(device)
    except Exception as e:
        print(f"❌ 1DCNN权重加载失败: {e}")
        return None
    
    print(f"✅ 1DCNN模型加载完成")
    return model

def process_root_file(input_file, mlp_model, cnn1d_model, parnet_model, 
                     output_file=None, batch_size=1000, device='cpu'):
    """处理ROOT文件，进行预测并保存结果"""
    
    print(f"📁 读取ROOT文件: {input_file}")
    file = ROOT.TFile.Open(input_file, "READ")
    tree = file.Get("EventTree")
    
    # 设置分支地址 - 使用layer-level数据，只需要Hit_Z和Hit_E
    Hit_Z = ROOT.std.vector('double')()
    Hit_E = ROOT.std.vector('double')()
    Truth_KE = array.array('d', [0])
    
    tree.SetBranchAddress("Hit_Z", Hit_Z)
    tree.SetBranchAddress("Hit_Energy", Hit_E)
    tree.SetBranchAddress("ParticleKinEnergy", Truth_KE)
    
    n_entries = tree.GetEntries()
    print(f"📊 总事件数: {n_entries:,}")
    
    # 处理数据 - 准备layer-level特征
    all_features_mlp_cnn = []  # MLP和1DCNN使用相同的120维特征
    all_features_parnet = []  # ParNet使用40个节点，每个节点4个特征
    all_truth_ke = []
    valid_indices = []
    
    print("🔄 处理事件数据（layer-level特征）...")
    for i in tqdm(range(min(50000, n_entries)), desc="Processing events"):
        tree.GetEntry(i)
        
        # 创建layer-level特征 - 与ParNet/predict/predict.py保持一致
        n_layers = 40
        layer_thickness = 30.0  # mm
        E = [0.] * n_layers
        N = [0.] * n_layers
        layer_z = [0.] * n_layers  # 每层的平均Z坐标
        
        for j in range(Hit_Z.size()):
            if Hit_E[j] < 0.5:  # 能量阈值
                continue
            z = Hit_Z[j]
            e = Hit_E[j]
            
            # 计算属于哪一层 (layer index: 0-39)
            layer_idx = int(z / layer_thickness)
            if layer_idx >= n_layers:
                layer_idx = n_layers - 1
            elif layer_idx < 0:
                layer_idx = 0
            
            # 累加该层的能量和Z坐标
            E[layer_idx] += e
            layer_z[layer_idx] += z
            N[layer_idx] += 1.
        
        # 计算每层的平均Z坐标
        for layer_idx in range(n_layers):
            if N[layer_idx] > 0:
                layer_z[layer_idx] /= N[layer_idx]
            else:
                # 如果该层没有hits，使用该层的中心Z坐标
                layer_z[layer_idx] = (layer_idx + 0.5) * layer_thickness
        
        # 计算 E/N (能量/击中数)
        EoN = [0.] * n_layers
        for j in range(n_layers):
            if N[j] > 0:
                EoN[j] = E[j] / N[j]
            else:
                EoN[j] = 0.
        
        # MLP和1DCNN的特征: [E, N, EoN] -> 120维
        features_mlp_cnn = E + N + EoN
        all_features_mlp_cnn.append(features_mlp_cnn)
        
        # ParNet的特征: 40个节点，每个节点4个特征 [Z_norm, E_norm, N_norm, EoN_norm]
        # 与ParNet/predict/predict.py保持一致：使用相同的归一化函数
        # 将列表转换为numpy数组以支持向量化操作
        layer_z_array = np.array(layer_z)
        z_norm = normalize_coordinate(layer_z_array, 'Z')
        e_norm = normalize_layer_energy(np.array(E))
        hit_count_norm = normalize_layer_hit_count(np.array(N))
        e_over_n_norm = normalize_e_over_n(np.array(EoN))
        
        # 创建PyTorch Geometric Data对象，每个事件固定40个点，每个点4个特征：Z坐标、能量、击中数、E/N
        parnet_data = Data(
            x=torch.stack([
                torch.tensor(z_norm, dtype=torch.float32).view(-1, 1),        # Z坐标（归一化）
                torch.tensor(e_norm, dtype=torch.float32).view(-1, 1),       # 能量（归一化）
                torch.tensor(hit_count_norm, dtype=torch.float32).view(-1, 1), # 击中数（归一化）
                torch.tensor(e_over_n_norm, dtype=torch.float32).view(-1, 1)  # E/N（归一化）
            ], dim=1)
        )
        all_features_parnet.append(parnet_data)
        
        all_truth_ke.append(Truth_KE[0])
        valid_indices.append(i)
    
    if not all_features_mlp_cnn:
        print("❌ 没有有效事件")
        file.Close()
        return None
    
    print(f"✅ 有效事件数: {len(all_features_mlp_cnn):,}")
    
    # 转换为张量
    features_mlp_cnn_tensor = torch.tensor(all_features_mlp_cnn, dtype=torch.float32)
    truth_ke_tensor = torch.tensor(all_truth_ke, dtype=torch.float32)
    
    # 归一化特征（使用gen.py中的固定归一化参数）
    # 分离特征
    E_features = features_mlp_cnn_tensor[:, :40]
    N_features = features_mlp_cnn_tensor[:, 40:80]
    EoN_features = features_mlp_cnn_tensor[:, 80:120]
    
    # 使用gen.py中的固定归一化参数进行归一化
    E_norm = normalize_layer_e(E_features)
    N_norm = normalize_layer_n(N_features)
    EoN_norm = normalize_layer_etn(EoN_features)
    
    features_mlp_cnn_normalized = torch.cat([E_norm, N_norm, EoN_norm], dim=1)
    
    print(f"✅ MLP/1DCNN特征归一化完成（使用gen.py固定参数）:")
    print(f"  E: /371.3")
    print(f"  N: /57.0")
    print(f"  E/N: /100.0")
    
    # 将1DCNN需要的特征提前移到device，避免重复移动
    features_mlp_cnn_normalized_device = features_mlp_cnn_normalized.to(device)
    
    # ParNet数据准备 - all_features_parnet已经是Data对象列表
    parnet_data_list = all_features_parnet
    
    # 反归一化参数 - 使用gen.py中的固定范围 (1000-120000)
    truth_ke_min = 1000.0
    truth_ke_max = 120000.0
    
    # MLP预测
    print("🔮 进行MLP模型预测...")
    mlp_predictions = []
    mlp_model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(features_mlp_cnn_normalized), batch_size), desc="MLP Predicting"):
            batch_features = features_mlp_cnn_normalized[i:i+batch_size].to(device)
            batch_pred = mlp_model(batch_features)
            mlp_predictions.extend(batch_pred.cpu().numpy())
    mlp_predictions = np.array(mlp_predictions)
    mlp_predictions_denorm = denormalize_energy(mlp_predictions, truth_ke_min, truth_ke_max)
    
    # 1DCNN预测 - 使用已经移到device的特征
    print("🔮 进行1DCNN模型预测...")
    cnn1d_predictions = []
    cnn1d_model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(features_mlp_cnn_normalized_device), batch_size), desc="1DCNN Predicting"):
            batch_features = features_mlp_cnn_normalized_device[i:i+batch_size]
            batch_pred = cnn1d_model(batch_features)
            cnn1d_predictions.extend(batch_pred.cpu().numpy())
    cnn1d_predictions = np.array(cnn1d_predictions)
    cnn1d_predictions_denorm = denormalize_energy(cnn1d_predictions, truth_ke_min, truth_ke_max)
    
    # ParNet预测 - 与ParNet/predict/predict.py保持一致
    print("🔮 进行ParNet模型预测...")
    parnet_predictions = []
    parnet_model.eval()
    parnet_model.to(device)
    
    # ParNet批量预测：使用k-NN图构建和EdgeConv层
    with torch.no_grad():
        for i in tqdm(range(0, len(parnet_data_list), batch_size), desc="ParNet Predicting"):
            # 获取当前批次的数据
            batch_data = parnet_data_list[i:i+batch_size]
            
            # 使用DataLoader创建批次
            batch_loader = DataLoader(batch_data, batch_size=len(batch_data), shuffle=False)
            batch = next(iter(batch_loader))
            batch = batch.to(device)
            
            # ParNet图构建：使用k-NN算法构建图结构，只使用z坐标计算距离
            # 与ParNet/predict/predict.py保持一致：使用x_flat.view
            x_flat = batch.x.view(batch.x.size(0), -1)
            # 只使用z坐标（第一个特征）计算KNN图距离，与train.py保持一致
            # 默认k=5，与ParNet/predict/predict.py保持一致
            edge_index = knn_graph(x_flat[:, 0:1], k=5, batch=batch.batch)
            
            # ParNet批量预测：通过EdgeConv层处理图结构
            batch_pred = parnet_model(x_flat, edge_index, batch.batch)
            
            # 将预测结果添加到列表中
            parnet_predictions.extend(batch_pred.cpu().numpy())
    
    parnet_predictions = np.array(parnet_predictions)
    
    # 预测结果反归一化（与train.py保持一致）
    parnet_predictions_denorm = denormalize_energy(parnet_predictions.flatten(), truth_ke_min, truth_ke_max)
    
    print(f"📊 预测统计:")
    print(f"  MLP预测范围: {mlp_predictions_denorm.min():.2f} - {mlp_predictions_denorm.max():.2f} MeV")
    print(f"  1DCNN预测范围: {cnn1d_predictions_denorm.min():.2f} - {cnn1d_predictions_denorm.max():.2f} MeV")
    print(f"  ParNet预测范围: {parnet_predictions_denorm.min():.2f} - {parnet_predictions_denorm.max():.2f} MeV")
    print(f"  真实范围: {truth_ke_tensor.min():.2f} - {truth_ke_tensor.max():.2f} MeV")
    
    # 创建输出文件
    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = f"{base_name}_multi_prediction.root"
    
    print(f"💾 保存结果到: {output_file}")
    create_output_root(input_file, output_file, valid_indices, 
                      mlp_predictions_denorm, cnn1d_predictions_denorm, parnet_predictions_denorm)
    
    file.Close()
    return output_file

def create_output_root(input_file, output_file, valid_indices, mlp_predictions, cnn1d_predictions, parnet_predictions):
    """创建包含三个模型预测结果的ROOT文件"""
    
    # 打开输入文件
    input_file_obj = ROOT.TFile.Open(input_file, "READ")
    input_tree = input_file_obj.Get("EventTree")
    
    # 创建输出文件
    output_file_obj = ROOT.TFile.Open(output_file, "RECREATE")
    output_tree = input_tree.CloneTree(0)  # 克隆树结构但不复制数据
    
    # 添加新的分支 - 三个模型的预测结果
    score_mlp = array.array('d', [0])
    score_cnn = array.array('d', [0])
    score_parnet = array.array('d', [0])
    
    output_tree.Branch("score_mlp", score_mlp, "score_mlp/D")
    output_tree.Branch("score_cnn", score_cnn, "score_cnn/D")
    output_tree.Branch("score_parnet", score_parnet, "score_parnet/D")
    
    # 复制有效事件
    print("📝 复制事件到输出文件...")
    for i, (idx, mlp_pred, cnn_pred, parnet_pred) in enumerate(tqdm(zip(valid_indices, mlp_predictions, cnn1d_predictions, parnet_predictions), 
                                               desc="Copying events", total=len(valid_indices))):
        input_tree.GetEntry(idx)
        
        # 设置新分支的值
        score_mlp[0] = mlp_pred
        score_cnn[0] = cnn_pred
        score_parnet[0] = parnet_pred
        
        # 复制原始数据
        output_tree.Fill()
    
    # 写入并关闭文件
    output_tree.Write()
    output_file_obj.Close()
    input_file_obj.Close()
    
    print(f"✅ 输出文件已保存: {output_file}")
    print(f"   分支: score_mlp, score_cnn, score_parnet")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='多模型推理脚本：MLP、1DCNN、ParNet')
    parser.add_argument('--input', type=str, required=True, help='输入ROOT文件路径')
    parser.add_argument('--mlp_model', type=str, default='/home/wangzhen/CEPC/AHCAL/energy/MLP/output_pt_mlp/best_model.pth', help='MLP模型文件路径')
    parser.add_argument('--cnn1d_model', type=str, default='/home/wangzhen/CEPC/AHCAL/energy/1DCNN/output_1dcnn/best_model.pth', help='1DCNN模型文件路径')
    parser.add_argument('--parnet_model', type=str, default='/home/wangzhen/CEPC/AHCAL/energy/ParNet/output_parnet/best_model.pth', help='ParNet模型文件路径')
    parser.add_argument('--output', type=str, default=None, help='输出ROOT文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=1000, help='批处理大小')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    parser.add_argument('--hidden_sizes', type=int, nargs='+', default=[1024, 512, 256], 
                       help='MLP隐藏层大小（需与训练时保持一致）')
    parser.add_argument('--dropout', type=float, default=0.3, help='MLP Dropout率（需与训练时保持一致）')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    if not os.path.exists(args.mlp_model):
        print(f"❌ MLP模型文件不存在: {args.mlp_model}")
        return
    
    if not os.path.exists(args.cnn1d_model):
        print(f"❌ 1DCNN模型文件不存在: {args.cnn1d_model}")
        return
    
    if not os.path.exists(args.parnet_model):
        print(f"❌ ParNet模型文件不存在: {args.parnet_model}")
        return
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"💻 使用设备: {device}")
    
    print("🚀 开始多模型推理（MLP、1DCNN、ParNet）...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 MLP模型文件: {args.mlp_model}")
    print(f"🤖 1DCNN模型文件: {args.cnn1d_model}")
    print(f"🤖 ParNet模型文件: {args.parnet_model}")
    print(f"🔧 MLP模型参数: hidden_sizes={args.hidden_sizes}, dropout={args.dropout}")
    print(f"📊 归一化参数: E/371.3, N/57.0, E/N/100.0 (与gen.py一致)")
    print(f"📊 反归一化范围: 1000-120000 MeV (与gen.py一致)")
    print("=" * 60)
    
    # 加载三个模型
    mlp_model = load_mlp_model(
        args.mlp_model, 
        hidden_sizes=args.hidden_sizes, 
        dropout=args.dropout,
        device=device
    )
    
    cnn1d_model = load_1dcnn_model(args.cnn1d_model, device)
    
    parnet_model = load_parnet_model(args.parnet_model, device)
    
    if mlp_model is None or cnn1d_model is None or parnet_model is None:
        print("❌ 模型加载失败")
        return
    
    # 进行预测
    output_file = process_root_file(
        args.input, mlp_model, cnn1d_model, parnet_model,
        args.output, args.batch_size, device
    )
    
    if output_file:
        print(f"\n🎉 推理完成!")
        print(f"📄 输出文件: {output_file}")
        print(f"📊 输出分支: score_mlp, score_cnn, score_parnet")
    else:
        print(f"\n❌ 推理失败!")

if __name__ == "__main__":
    main()
