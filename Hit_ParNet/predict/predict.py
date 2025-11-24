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
        # 修改fc1输入维度：原特征(node_feat_size + 256) + 能量总和(1) = node_feat_size + 256 + 1
        self.fc1 = nn.Linear(node_feat_size + 256 + 1, self.fc_size)
        self.fc2 = nn.Linear(self.fc_size, self.num_classes)
        self.dropout = nn.Dropout(dropout)
        # self.sig = nn.Sigmoid()

    def forward(self, x, edge_index, batch=None, sumE=None):
        # input transformations

        # useful placeholders for LRP studies
        out = self.edge_conv_block(x, edge_index)
        x = torch.cat((out, x), dim=1)  # concatenating with latent features i.e. skip connections per EdgeConvBlock

        if batch is None:
            x = x.sum(axis=0)
            # 如果没有batch，sumE应该是标量
            if sumE is not None:
                if sumE.dim() == 0:
                    sumE = sumE.unsqueeze(0)  # () -> (1,)
                elif sumE.dim() > 1:
                    sumE = sumE.view(-1)[0]  # 取第一个元素
        else:
            x = global_mean_pool(x, batch)  # [B, node_feat_size + 256]
            # 从batch中提取sumE（如果提供）
            if sumE is not None:
                # 确保sumE是 [B, 1] 形状
                if sumE.dim() == 0:
                    sumE = sumE.unsqueeze(0).unsqueeze(0)  # () -> (1, 1)
                elif sumE.dim() == 1:
                    sumE = sumE.unsqueeze(1)  # [B] -> [B, 1]
                # 如果sumE是 [B, 1]，直接使用
            else:
                # 如果没有提供sumE，使用零填充（向后兼容）
                batch_size = x.size(0)
                sumE = torch.zeros(batch_size, 1, device=x.device, dtype=x.dtype)
        
        # 拼接图特征和能量总和
        x = torch.cat([x, sumE], dim=1)  # [B, node_feat_size + 256 + 1]

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        # x = self.sig(x)

        return x
def create_model(node_feat_size=4, num_classes=1, depth=3, dropout=0.1, device=None):
    """创建ParNet (ParticleNet) 模型 - 与train.py保持一致"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"🏗️  创建ParNet模型...")
    model_kwargs = {
        "node_feat_size": node_feat_size,
        "num_classes": num_classes,
        "depth": depth,
        "dropout": dropout,
    }
    model = ParticleNet(**model_kwargs)
    model.to(device)  # 立即移动到设备，与train.py保持一致
    print(f"✅ ParNet模型创建完成并移动到 {device}")
    print(f"   节点特征维度: {node_feat_size} (X坐标 + Y坐标 + Z坐标 + 能量)")
    return model

def denormalize_energy(normalized_energy):
    """反归一化目标能量 - 与train.py保持一致"""
    return normalized_energy * (120000.0 - 1000.0) + 1000.0

def load_model_and_ranges(model_path, device='cpu'):
    """加载ParNet模型 - 与train.py保持一致
    自动检测模型参数（depth, dropout）从state_dict
    """
    print(f"📁 加载ParNet模型: {model_path}")
    
    # 加载模型权重
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None
    
    # 自动检测模型参数
    # EdgeConvBlock的结构：
    # - 第一层：Linear (nn.0) -> BatchNorm (nn.1) -> ReLU (nn.2)
    # - 后续 depth 层：Linear (nn.3,6,9...) -> BatchNorm (nn.4,7,10...) -> ReLU (nn.5,8,11...)
    # 所以总共有 1 + depth 个 Linear 层，每个 Linear 层索引是 3*i (i=0,1,2,...)
    depth = 3  # 默认值
    dropout = 0.1  # 默认值
    
    # 尝试从state_dict中检测depth
    # 查找所有 edge_conv_block.edge_conv.nn.*.weight 键，提取索引
    import re
    edge_conv_weight_keys = [k for k in state_dict.keys() if 'edge_conv_block.edge_conv.nn' in k and '.weight' in k]
    
    if len(edge_conv_weight_keys) > 0:
        # 提取所有 Linear 层的索引（每3个模块一组：Linear, BatchNorm, ReLU）
        # Linear 层的索引是 0, 3, 6, 9, 12, ...
        indices = []
        for key in edge_conv_weight_keys:
            # 提取 nn.后面的数字
            match = re.search(r'nn\.(\d+)\.weight', key)
            if match:
                indices.append(int(match.group(1)))
        
        if len(indices) > 0:
            max_index = max(indices)
            # Linear 层的索引是 0, 3, 6, 9, 12, 15, 18, 21, ...
            # 第一个 Linear 是 nn.0（输入层），后续的 Linear 是 nn.3, nn.6, nn.9, ...
            # 如果最后一个 Linear 是 nn.21，那么 depth = 21 / 3 = 7
            # 但我们需要检查所有可能的 Linear 层索引
            linear_indices = sorted([idx for idx in indices if idx % 3 == 0])  # 只取能被3整除的索引（Linear层）
            if len(linear_indices) > 0:
                # 第一个是输入层 (nn.0)，后续的是 depth 层
                # 最后一个 Linear 索引 = 3 * depth，所以 depth = 最后一个索引 / 3
                last_linear_index = linear_indices[-1]
                depth = last_linear_index // 3
                print(f"🔍 从state_dict检测到 Linear 层索引: {linear_indices}")
                print(f"   最后一个 Linear 层索引: {last_linear_index}, 推断 depth = {depth}")
            else:
                print(f"⚠️  无法从索引中提取 Linear 层，使用默认 depth = {depth}")
    
    # 检测node_feat_size（从fc1的输入维度推断）
    if 'fc1.weight' in state_dict:
        fc1_input_dim = state_dict['fc1.weight'].shape[1]
        # fc1的输入是 node_feat_size + 256（EdgeConv输出）+ 1（sumE）
        # 所以 node_feat_size = fc1_input_dim - 256 - 1
        node_feat_size = fc1_input_dim - 256 - 1
        print(f"🔍 检测到fc1输入维度: {fc1_input_dim}，推断 node_feat_size = {node_feat_size} (包含sumE)")
    else:
        node_feat_size = 4  # 默认值
    
    print(f"🔍 自动检测到模型结构:")
    print(f"  节点特征维度: {node_feat_size}")
    print(f"  EdgeConv深度: {depth}")
    print(f"  Dropout: {dropout}")
    
    # 创建模型
    model = create_model(
        node_feat_size=node_feat_size,
        num_classes=1,
        depth=depth,
        dropout=dropout,
        device=device
    )
    
    # 加载权重
    try:
        model.load_state_dict(state_dict)
        model.eval()
        print(f"✅ ParNet模型加载完成，模型设置为评估模式")
    except Exception as e:
        print(f"❌ 权重加载失败: {e}")
        return None
    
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

def normalize_hit_energy(hit_energy):
    """击中能量归一化到[0,1]范围 - 与gen.py保持一致"""
    # Hit能量使用240来归一化（与gen.py保持一致）
    return hit_energy / 240.0

def normalize_energy_sum(sumE_MeV):
    """归一化能量总和到[0,1]范围 - 与训练时保持一致"""
    return sumE_MeV / 2200.0

def process_root_file(input_file, model, output_file=None, batch_size=1000, device='cpu', 
                      k=12, energy_threshold=0.5):
    """处理ROOT文件，进行预测并保存结果 - 按照train.py的xyze格式（每个hit作为一个节点）"""
    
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
    
    # 处理数据 - 每个hit作为一个节点，包含x, y, z, e四个特征
    # 与gen.py保持一致：能量阈值0.5，最多保留128个hit（按能量排序）
    MAX_HITS = 128
    valid_indices = []
    data = []
    print("🔄 处理事件数据（xyze格式，每个hit作为一个节点）...")
    print(f"   能量阈值: {energy_threshold} MeV")
    print(f"   最多保留: {MAX_HITS} 个hit（按能量排序）")
    
    for i in tqdm(range(50000), desc="Processing events"):
        tree.GetEntry(i)
        
        # 计算所有hit的总能量（在限制数量之前）
        total_energy = 0.0
        for j in range(Hit_E.size()):
            if Hit_E[j] >= energy_threshold:
                total_energy += Hit_E[j]
        
        # 归一化总能量
        sumE_norm = normalize_energy_sum(total_energy)
        
        # 收集有效的hits（能量阈值过滤）
        valid_hits = []
        hit_energies = []  # 用于排序
        
        for j in range(Hit_E.size()):
            if Hit_E[j] >= energy_threshold:  # 能量阈值
                x = Hit_X[j]
                y = Hit_Y[j]
                z = Hit_Z[j]
                e = Hit_E[j]
                
                # 归一化坐标到[0,1]范围
                x_norm = normalize_coordinate(x, 'X')
                y_norm = normalize_coordinate(y, 'Y')
                z_norm = normalize_coordinate(z, 'Z')
                
                # 归一化能量到[0,1]范围（与gen.py保持一致）
                e_norm = normalize_hit_energy(e)
                
                valid_hits.append([x_norm, y_norm, z_norm, e_norm])
                hit_energies.append(e)  # 保存原始能量用于排序
        
        # 如果事件有有效hits，限制数量并创建Data对象
        if len(valid_hits) > 0:
            # 限制每个事例最多存储 MAX_HITS 个 hit（与gen.py一致）
            if len(valid_hits) > MAX_HITS:
                # 按能量从高到低排序，保留能量最高的 MAX_HITS 个
                hit_features_with_energy = list(zip(valid_hits, hit_energies))
                hit_features_with_energy.sort(key=lambda x: x[1], reverse=True)  # 按能量降序排序
                valid_hits = [feat for feat, _ in hit_features_with_energy[:MAX_HITS]]
            
            # 创建PyTorch Geometric Data对象，每个hit作为一个节点，包含x, y, z, e四个特征
            # 添加sumE字段存储归一化的总能量（与gen.py保持一致）
            data.append(Data(
                x=torch.tensor(valid_hits, dtype=torch.float32),  # (num_hits, 4)
                sumE=torch.tensor(sumE_norm, dtype=torch.float32)  # 归一化的总能量（标量）
            ))
            valid_indices.append(i)
    
    print(f"✅ 处理完成，有效事件: {len(data):,}")
    print("🔮 进行ParNet模型预测...")
    predictions = []
    
    # ParNet批量预测：使用k-NN图构建和EdgeConv层
    model.to(device)
    with torch.no_grad():
        # 使用DataLoader创建批次
        data_loader = DataLoader(data, batch_size=batch_size, shuffle=False)
        
        for batch in tqdm(data_loader, desc="Predicting"):
            batch = batch.to(device)
            
            # ParNet图构建：使用k-NN算法构建图结构，使用xyz坐标（前三个特征）计算距离
            x_flat = batch.x.view(batch.x.size(0), -1)
            # 使用xyz坐标（前三个特征）计算KNN图距离，与train.py保持一致
            edge_index = knn_graph(x_flat[:, 0:3], k=k, batch=batch.batch)
            
            # 从batch中提取sumE（如果存在）
            # PyTorch Geometric的DataLoader会自动将Data对象的sumE属性堆叠
            # 如果每个Data对象有sumE标量，batch后sumE应该是[B]形状
            sumE = None
            if hasattr(batch, 'sumE') and batch.sumE is not None:
                if batch.sumE.dim() == 0:
                    # 单个样本的情况
                    sumE = batch.sumE.unsqueeze(0).unsqueeze(0)  # () -> (1, 1)
                elif batch.sumE.dim() == 1:
                    # 多个样本的情况，sumE应该是[B]形状（每个图一个值）
                    sumE = batch.sumE.unsqueeze(1)  # [B] -> [B, 1]
                else:
                    # 如果sumE是[B, 1]形状，直接使用
                    sumE = batch.sumE
            
            # ParNet批量预测：通过EdgeConv层处理图结构，传递sumE
            batch_pred = model(x_flat, edge_index, batch.batch, sumE=sumE)
            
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
    parser = argparse.ArgumentParser(description='ParNet (ParticleNet) 模型推理脚本 - XYZE格式（每个hit作为一个节点）')
    parser.add_argument('--input', type=str, required=True, help='输入ROOT文件路径')
    parser.add_argument('--model', type=str, default='../output_ihep/best_model.pth', help='ParNet模型文件路径')
    parser.add_argument('--output', type=str, default=None, help='输出ROOT文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=256, help='批处理大小')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    parser.add_argument('--k', type=int, default=12, help='KNN图的K值（默认12，与train.py保持一致）')
    parser.add_argument('--energy_threshold', type=float, default=0.5, help='击中能量阈值（MeV），低于此值的hit将被过滤')
    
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
    
    print("🚀 开始ParNet模型推理（XYZE格式，每个hit作为一个节点）...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 ParNet模型文件: {args.model}")
    print(f"📦 批处理大小: {args.batch_size}")
    print(f"📊 数据格式: 每个hit作为一个节点，每个节点4个特征（X, Y, Z坐标 + 能量）")
    print(f"📊 击中能量归一化方法: energy/240.0 (与gen.py保持一致)")
    print(f"📊 总能量归一化方法: sumE/2200.0 (与gen.py保持一致)")
    print(f"📊 击中能量阈值: {args.energy_threshold:.2f} MeV")
    print(f"🔧 KNN图K值: {args.k} (使用xyz坐标计算距离)")
    print("=" * 60)
    
    # 加载ParNet模型
    model = load_model_and_ranges(args.model, device)
    
    if model is None:
        print("❌ 模型加载失败")
        return
    
    # 进行预测
    output_file = process_root_file(
        args.input, model,
        args.output, args.batch_size, device,
        args.k, args.energy_threshold
    )
    
    if output_file:
        print(f"\n🎉 ParNet推理完成!")
        print(f"📄 输出文件: {output_file}")
    else:
        print(f"\n❌ ParNet推理失败!")

if __name__ == "__main__":
    main()
