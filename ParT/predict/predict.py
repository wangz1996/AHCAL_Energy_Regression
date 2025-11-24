#!/usr/bin/env python
# coding: utf-8
"""
CaloParT模型推理脚本（Layer Level版本）：从ROOT文件读取数据，使用训练好的CaloParT模型进行预测，并保存结果
"""

import torch
import torch.nn as nn
import numpy as np
import ROOT
import array
import os
import argparse
from tqdm import tqdm
import warnings

# 抑制警告
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'


def normalize_target(E):
    """能量归一化 - 使用固定范围1000-120000进行0-1归一化"""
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
            nn.LayerNorm(256),  # 添加LayerNorm
            nn.ReLU(),
            nn.Dropout(0.1),  # 降低dropout
            nn.Linear(256, 128),
            nn.LayerNorm(128),  # 添加LayerNorm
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


def create_layer_features(Hit_Z, Hit_E, energy_threshold=0.5):
    """将ROOT文件中的hit数据转换为layer-level特征（40层，每层4个特征）
    
    返回:
        features: (40, 4) numpy数组，每层4个特征 [Z_norm, E_norm, N_norm, EoN_norm]
        mask: (40,) numpy数组，所有层都有效（全为1）
    """
    n_layers = 40
    layer_thickness = 30.0  # mm
    
    # 初始化每层的统计量
    layer_energy = np.zeros(n_layers)  # 每层的总能量
    layer_z = np.zeros(n_layers)  # 每层的平均Z坐标
    layer_hit_count = np.zeros(n_layers)  # 每层的击中数
    
    # 统计每层的hits和能量
    for j in range(Hit_Z.size()):
        if Hit_E[j] < energy_threshold:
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
    
    # 计算 E/N (能量/击中数)
    e_over_n = np.zeros(n_layers)
    for layer_idx in range(n_layers):
        if layer_hit_count[layer_idx] > 0:
            e_over_n[layer_idx] = layer_energy[layer_idx] / layer_hit_count[layer_idx]
        else:
            e_over_n[layer_idx] = 0.0
    
    # 归一化特征（与train.py保持一致）
    # 将列表转换为numpy数组以支持向量化操作
    layer_z_array = np.array(layer_z)
    z_norm = normalize_coordinate(layer_z_array, 'Z')  # (40,)
    e_norm = normalize_layer_e(layer_energy)  # (40,)
    n_norm = normalize_layer_n(layer_hit_count)  # (40,)
    eon_norm = normalize_layer_etn(e_over_n)  # (40,)
    
    # 组合成 (40, 4) 的特征矩阵
    features = np.stack([z_norm, e_norm, n_norm, eon_norm], axis=1).astype(np.float32)  # (40, 4)
    
    # 创建mask（所有层都有效）
    mask = np.ones(n_layers, dtype=np.float32)  # (40,)
    
    # 清理NaN和Inf
    features = np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
    
    return features, mask


def load_model(model_path, device='cuda', input_dim=None, embed_dim=128, num_heads=8, num_layers=4, num_layers_fixed=40):
    """加载训练好的模型（自动检测模型参数）"""
    print(f"📦 加载模型: {model_path}")
    
    # 先加载state_dict以检测参数
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    
    # 自动检测input_dim（Layer Level版本应该是4）
    if input_dim is None:
        if 'input_proj.weight' in state_dict:
            input_dim = state_dict['input_proj.weight'].shape[1]
            print(f"🔍 自动检测到input_dim: {input_dim}")
        else:
            input_dim = 4  # Layer Level默认值
            print(f"⚠️  无法检测input_dim，使用默认值: {input_dim}")
    
    # 自动检测embed_dim
    if 'input_proj.weight' in state_dict:
        detected_embed_dim = state_dict['input_proj.weight'].shape[0]
        if embed_dim != detected_embed_dim:
            print(f"🔍 检测到embed_dim: {detected_embed_dim}，使用检测值")
            embed_dim = detected_embed_dim
    
    # 自动检测num_layers（通过transformer层）
    num_layers_detected = 0
    while f'transformer.layers.{num_layers_detected}.self_attn.in_proj_weight' in state_dict:
        num_layers_detected += 1
    if num_layers_detected > 0:
        print(f"🔍 自动检测到num_layers: {num_layers_detected}")
        num_layers = num_layers_detected
    
    model = SimpleCaloParT(
        input_dim=input_dim,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        num_layers_fixed=num_layers_fixed
    )
    
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    print(f"✅ 模型加载完成")
    print(f"   特征维度: {input_dim} (Layer Level: Z, E, N, E/N)")
    print(f"   Embedding维度: {embed_dim}")
    print(f"   注意力头数: {num_heads}")
    print(f"   Transformer层数: {num_layers}")
    print(f"   固定层数: {num_layers_fixed}")
    
    return model


def process_root_file(input_file, model, output_file=None, batch_size=32, 
                     energy_threshold=0.5, max_events=None, device='cuda'):
    """处理ROOT文件，进行预测并保存结果（Layer Level版本）"""
    
    print(f"📁 读取ROOT文件: {input_file}")
    file = ROOT.TFile.Open(input_file, "READ")
    tree = file.Get("EventTree")
    
    if tree is None:
        print(f"❌ 未找到EventTree，请检查ROOT文件")
        file.Close()
        return None
    
    # Layer Level只需要Hit_Z和Hit_E
    Hit_Z = ROOT.std.vector('double')()
    Hit_E = ROOT.std.vector('double')()
    Truth_KE = array.array('d', [0])
    
    tree.SetBranchAddress("Hit_Z", Hit_Z)
    tree.SetBranchAddress("Hit_Energy", Hit_E)
    tree.SetBranchAddress("ParticleKinEnergy", Truth_KE)
    
    n_entries = tree.GetEntries()
    if max_events is not None:
        n_entries = min(n_entries, max_events)
    
    print(f"📊 总事件数: {n_entries:,}")
    
    # 处理数据（Layer Level格式）
    all_features = []
    all_masks = []
    all_truth_ke = []
    valid_indices = []
    
    print("🔄 处理事件数据（Layer Level格式）...")
    for i in tqdm(range(min(n_entries, 50000)), desc="Processing events"):
        tree.GetEntry(i)
        
        # 创建layer-level特征 (40, 4)
        features, mask = create_layer_features(Hit_Z, Hit_E, energy_threshold)
        
        all_features.append(features)
        all_masks.append(mask)
        all_truth_ke.append(Truth_KE[0])
        valid_indices.append(i)
    
    if not all_features:
        print("❌ 没有有效事件")
        file.Close()
        return None
    
    print(f"✅ 有效事件数: {len(all_features):,}")
    
    # 转换为tensor
    all_features = torch.from_numpy(np.stack(all_features)).float()  # (N, 40, 4)
    all_masks = torch.from_numpy(np.stack(all_masks)).float()  # (N, 40)
    all_truth_ke = np.array(all_truth_ke)
    
    # 清理NaN和Inf
    all_features = torch.nan_to_num(all_features, nan=0.0, posinf=1e6, neginf=-1e6)
    
    print("🔮 进行模型预测...")
    predictions = []
    
    # 批量预测
    with torch.no_grad():
        for i in tqdm(range(0, len(all_features), batch_size), desc="Predicting"):
            batch_features = all_features[i:i+batch_size].to(device)
            batch_masks = all_masks[i:i+batch_size].to(device)
            
            batch_pred = model(batch_features, batch_masks)
            predictions.extend(batch_pred.cpu().numpy())
    
    predictions = np.array(predictions)
    
    # 反归一化预测结果
    predictions_denorm = denormalize_energy(predictions)
    truth_ke_tensor = all_truth_ke
    
    print(f"📊 预测统计:")
    print(f"  预测范围: {predictions_denorm.min():.2f} - {predictions_denorm.max():.2f} MeV")
    print(f"  真实范围: {truth_ke_tensor.min():.2f} - {truth_ke_tensor.max():.2f} MeV")
    
    # 计算评估指标
    mse = np.mean((predictions_denorm - truth_ke_tensor) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions_denorm - truth_ke_tensor))
    
    print(f"📈 评估指标:")
    print(f"  RMSE: {rmse:.2f} MeV")
    print(f"  MAE: {mae:.2f} MeV")
    
    # 创建输出文件
    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = f"{base_name}_calopart_prediction.root"
    
    print(f"💾 保存结果到: {output_file}")
    create_output_root(input_file, output_file, valid_indices, predictions_denorm, truth_ke_tensor)
    
    file.Close()
    return output_file


def create_output_root(input_file, output_file, valid_indices, predictions, truth_values):
    """创建包含预测结果的ROOT文件（复制原始文件的所有分支）"""
    
    # 打开输入文件
    input_file_obj = ROOT.TFile.Open(input_file, "READ")
    input_tree = input_file_obj.Get("EventTree")
    
    if input_tree is None:
        print(f"❌ 未找到EventTree")
        input_file_obj.Close()
        return
    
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
    for idx, pred, truth in tqdm(zip(valid_indices, predictions, truth_values), 
                                  desc="Copying events", total=len(valid_indices)):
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
    parser = argparse.ArgumentParser(description='CaloParT模型推理脚本')
    parser.add_argument('--input', type=str,
                        help='输入ROOT文件路径（默认: /home/wangzhen/CEPC/AHCAL/MC.root）')
    parser.add_argument('--model', type=str, default='../output_calopart/best_model.pth',
                        help='模型文件路径（默认: ./output_calopart/best_model.pth）')
    parser.add_argument('--output', type=str, default=None,
                        help='输出ROOT文件路径（可选，默认自动生成）')
    parser.add_argument('--batch_size', type=int, default=32, help='批处理大小（默认32）')
    parser.add_argument('--energy_threshold', type=float, default=0.5, help='能量阈值（MeV，默认0.5）')
    parser.add_argument('--max_events', type=int, default=None, help='最大处理事件数（默认处理所有事件）')
    parser.add_argument('--embed_dim', type=int, default=128, help='Embedding维度（默认128，需与训练时一致）')
    parser.add_argument('--num_heads', type=int, default=8, help='注意力头数（默认8，需与训练时一致）')
    parser.add_argument('--num_layers', type=int, default=4, help='Transformer层数（默认4，需与训练时一致）')
    parser.add_argument('--input_dim', type=int, default=None, help='输入特征维度（默认自动检测，Layer Level应该是4）')
    parser.add_argument('--num_layers_fixed', type=int, default=40, help='固定层数（默认40，Layer Level）')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='设备（默认cuda）')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    if not os.path.exists(args.model):
        print(f"❌ 模型文件不存在: {args.model}")
        return
    
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    
    print("🚀 开始CaloParT模型推理（Layer Level版本）...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 模型文件: {args.model}")
    print(f"📊 批处理大小: {args.batch_size}")
    print(f"🔧 设备: {device}")
    print("=" * 60)
    
    # 加载模型（自动检测参数）
    model = load_model(
        args.model, device, 
        input_dim=args.input_dim,  # None表示自动检测
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_layers_fixed=args.num_layers_fixed
    )
    
    # 进行预测
    output_file = process_root_file(
        args.input, model, args.output, args.batch_size,
        energy_threshold=args.energy_threshold,
        max_events=args.max_events,
        device=device
    )
    
    if output_file:
        print(f"\n🎉 推理完成!")
        print(f"📄 输出文件: {output_file}")
    else:
        print(f"\n❌ 推理失败!")


if __name__ == "__main__":
    main()

