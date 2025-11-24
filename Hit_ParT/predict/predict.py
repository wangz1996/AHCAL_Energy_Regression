#!/usr/bin/env python
# coding: utf-8
"""
CaloParT模型推理脚本：从ROOT文件读取数据，使用训练好的CaloParT模型进行预测，并保存结果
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


def normalize_energy(E, min_val=1000.0, max_val=120000.0):
    """能量归一化"""
    return (E - min_val) / (max_val - min_val)


def denormalize_energy(normalized_E, min_val=1000.0, max_val=120000.0):
    """反归一化能量"""
    return normalized_E * (max_val - min_val) + min_val


def normalize_hit(E, min_val=0.50, max_val=239.79):
    """击中能量归一化"""
    E = np.clip(E, min_val, max_val)
    return (E - min_val) / (max_val - min_val)


def normalize_energy_sum(sumE_MeV):
    """归一化能量总和到[0,1]范围 - 与训练时保持一致"""
    return sumE_MeV / 2200.0


class SimpleCaloParT(nn.Module):
    """简化的量能器ParticleTransformer模型"""
    
    def __init__(self, input_dim=7, embed_dim=128, num_heads=8, num_layers=4, max_hits=128):
        super().__init__()
        
        self.input_proj = nn.Linear(input_dim, embed_dim)
        nn.init.xavier_uniform_(self.input_proj.weight, gain=1.0)
        nn.init.zeros_(self.input_proj.bias)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.05,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 修改FC层输入维度：原特征(embed_dim) + 能量总和(1) = embed_dim + 1
        self.fc = nn.Sequential(
            nn.Linear(embed_dim + 1, 256),  # 输入维度增加1（用于sumE）
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
        
        for m in self.fc:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
    
    def forward(self, features, vectors, mask, sumE=None):
        # features: (B, max_hits, feature_dim)
        # mask: (B, max_hits)
        # sumE: (B,) 或标量 - 归一化的总能量
        
        # 检查输入
        features = torch.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 投影到embedding空间
        x = self.input_proj(features)  # (B, max_hits, embed_dim)
        
        # 应用mask（将padding位置设为0）
        mask_expanded = mask.unsqueeze(-1)  # (B, max_hits, 1)
        x = x * mask_expanded
        
        # Transformer编码
        # 确保mask是bool类型
        padding_mask = (1 - mask).bool()
        x = self.transformer(x, src_key_padding_mask=padding_mask)  # (B, max_hits, embed_dim)
        
        # 全局平均池化（只对有效hit）
        x = x * mask_expanded
        mask_sum = mask.sum(dim=1, keepdim=True)
        mask_sum = torch.clamp(mask_sum, min=1.0)  # 确保至少为1，避免除零
        x = x.sum(dim=1) / mask_sum  # (B, embed_dim)
        
        # 检查中间结果
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 处理sumE：确保是 (B, 1) 形状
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
        
        # 拼接Transformer特征和总能量
        x = torch.cat([x, sumE], dim=1)  # (B, embed_dim + 1)
        
        # 回归输出
        output = self.fc(x)  # (B, 1)
        output = output.squeeze(-1)  # (B,)
        
        # 限制输出范围在合理区间（归一化后的能量应该在[0,1]附近）
        output = torch.clamp(output, min=-1.0, max=2.0)
        
        # 最终检查
        output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)
        return output


def hits_to_particles(Hit_X, Hit_Y, Hit_Z, Hit_E, energy_threshold=0.5, use_log_energy=True):
    """将ROOT文件中的hit数据转换为粒子集合（与sample.py保持一致）
    
    Args:
        use_log_energy: 是否使用log能量特征（True=7维，False=6维）
    """
    hits = []
    
    total_energy = sum(Hit_E[i] for i in range(Hit_E.size()) if Hit_E[i] > energy_threshold)
    if total_energy < 1e-6:
        total_energy = 1.0
    
    center_x = 0.0
    center_y = 0.0
    center_z = 0.0
    valid_hits_for_center = 0
    
    for i in range(Hit_E.size()):
        if Hit_E[i] > energy_threshold:
            center_x += Hit_X[i] * Hit_E[i]
            center_y += Hit_Y[i] * Hit_E[i]
            center_z += Hit_Z[i] * Hit_E[i]
            valid_hits_for_center += Hit_E[i]
    
    if valid_hits_for_center > 0:
        center_x /= valid_hits_for_center
        center_y /= valid_hits_for_center
        center_z /= valid_hits_for_center
    
    for i in range(Hit_E.size()):
        energy = Hit_E[i]
        if energy <= energy_threshold:
            continue
        
        x, y, z = Hit_X[i], Hit_Y[i], Hit_Z[i]
        normalized_energy = normalize_hit(energy)
        
        dx = x - center_x
        dy = y - center_y
        dz = z - center_z
        dr = np.sqrt(dx**2 + dy**2 + dz**2)
        
        x_min, x_max = -342.551, 342.549
        y_min, y_max = -340.557, 344.543
        z_min, z_max = 0.0, 1170.0
        
        norm_x = (x - x_min) / (x_max - x_min) if (x_max - x_min) > 0 else 0.5
        norm_y = (y - y_min) / (y_max - y_min) if (y_max - y_min) > 0 else 0.5
        norm_z = (z - z_min) / (z_max - z_min) if (z_max - z_min) > 0 else 0.0
        
        relative_energy = energy / total_energy if total_energy > 0 else 0.0
        relative_energy = np.clip(relative_energy, 0.0, 1.0)
        
        norm_x = np.clip(norm_x, 0.0, 1.0)
        norm_y = np.clip(norm_y, 0.0, 1.0)
        norm_z = np.clip(norm_z, 0.0, 1.0)
        
        dr_norm = dr / 1000.0
        dr_norm = np.clip(dr_norm, 0.0, 2.0)
        
        # 根据use_log_energy决定特征维度
        if use_log_energy:
            log_energy = np.log(energy + 1e-6)
            log_energy = np.clip(log_energy, -10.0, 10.0)
            features = [
                log_energy,
                normalized_energy,
                relative_energy,
                norm_x,
                norm_y,
                norm_z,
                dr_norm,
            ]
        else:
            features = [
                normalized_energy,
                relative_energy,
                norm_x,
                norm_y,
                norm_z,
                dr_norm,
            ]
        
        features_array = np.array(features, dtype=np.float32)
        if not np.all(np.isfinite(features_array)):
            features_array = np.nan_to_num(features_array, nan=0.0, posinf=1.0, neginf=-1.0)
            features = features_array.tolist()
        
        vectors = [
            dx * energy / 1000.0,
            dy * energy / 1000.0,
            dz * energy / 1000.0,
            energy,
        ]
        
        hits.append((features, vectors))
    
    if len(hits) == 0:
        feature_dim = 7 if use_log_energy else 6
        features = np.zeros((1, feature_dim), dtype=np.float32)
        vectors = np.zeros((1, 4), dtype=np.float32)
        mask = np.array([0], dtype=np.float32)
        return features, vectors, mask
    
    features = np.array([h[0] for h in hits], dtype=np.float32)
    vectors = np.array([h[1] for h in hits], dtype=np.float32)
    mask = np.ones(len(hits), dtype=np.float32)
    
    return features, vectors, mask


def pad_particles(features, vectors, mask, max_num_hits=128, use_log_energy=True):
    """将粒子集合填充到固定长度（与sample.py保持一致）"""
    num_hits = len(features)
    
    if num_hits >= max_num_hits:
        # 根据特征维度选择能量索引
        if use_log_energy:
            energy_idx = 1  # 7维：log能量(0), 归一化能量(1), ...
        else:
            energy_idx = 0  # 6维：归一化能量(0), ...
        sorted_idx = np.argsort(features[:, energy_idx])[::-1][:max_num_hits]
        features = features[sorted_idx]
        vectors = vectors[sorted_idx]
        mask = mask[sorted_idx]
        num_hits = max_num_hits
    else:
        pad_len = max_num_hits - num_hits
        features = np.pad(features, ((0, pad_len), (0, 0)), mode='constant', constant_values=0)
        vectors = np.pad(vectors, ((0, pad_len), (0, 0)), mode='constant', constant_values=0)
        mask = np.pad(mask, (0, pad_len), mode='constant', constant_values=0)
    
    return features, vectors, mask


def load_model(model_path, device='cuda', input_dim=None, embed_dim=128, num_heads=8, num_layers=4, max_hits=128):
    """加载训练好的模型（自动检测模型参数）"""
    print(f"📦 加载模型: {model_path}")
    
    # 先加载state_dict以检测参数
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    
    # 自动检测input_dim
    if input_dim is None:
        if 'input_proj.weight' in state_dict:
            input_dim = state_dict['input_proj.weight'].shape[1]
            print(f"🔍 自动检测到input_dim: {input_dim}")
        else:
            input_dim = 7  # 默认值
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
        max_hits=max_hits
    )
    
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    print(f"✅ 模型加载完成")
    print(f"   特征维度: {input_dim}")
    print(f"   Embedding维度: {embed_dim}")
    print(f"   注意力头数: {num_heads}")
    print(f"   Transformer层数: {num_layers}")
    print(f"   最大粒子数: {max_hits}")
    
    # 根据input_dim确定是否使用log能量
    use_log_energy = (input_dim == 7)
    print(f"   使用log能量特征: {use_log_energy}")
    
    return model, use_log_energy


def process_root_file(input_file, model, output_file=None, batch_size=32, 
                     max_num_hits=128, energy_threshold=0.5, max_events=None, device='cuda', use_log_energy=True):
    """处理ROOT文件，进行预测并保存结果"""
    
    print(f"📁 读取ROOT文件: {input_file}")
    file = ROOT.TFile.Open(input_file, "READ")
    tree = file.Get("EventTree")
    
    if tree is None:
        print(f"❌ 未找到EventTree，请检查ROOT文件")
        file.Close()
        return None
    
    Hit_X = ROOT.std.vector('double')()
    Hit_Y = ROOT.std.vector('double')()
    Hit_Z = ROOT.std.vector('double')()
    Hit_E = ROOT.std.vector('double')()
    Truth_KE = array.array('d', [0])
    
    tree.SetBranchAddress("Hit_X", Hit_X)
    tree.SetBranchAddress("Hit_Y", Hit_Y)
    tree.SetBranchAddress("Hit_Z", Hit_Z)
    tree.SetBranchAddress("Hit_Energy", Hit_E)
    tree.SetBranchAddress("ParticleKinEnergy", Truth_KE)
    
    n_entries = tree.GetEntries()
    if max_events is not None:
        n_entries = min(n_entries, max_events)
    
    print(f"📊 总事件数: {n_entries:,}")
    
    # 处理数据
    all_features = []
    all_vectors = []
    all_masks = []
    all_sumE = []  # 存储归一化的总能量
    all_truth_ke = []
    valid_indices = []
    
    print("🔄 处理事件数据...")
    for i in tqdm(range(50000), desc="Processing events"):
        tree.GetEntry(i)
        
        # 计算所有hit的总能量（在限制数量之前）
        total_energy = 0.0
        for j in range(Hit_E.size()):
            if Hit_E[j] > energy_threshold:
                total_energy += Hit_E[j]
        
        # 归一化总能量
        sumE_norm = normalize_energy_sum(total_energy)
        
        features, vectors, mask = hits_to_particles(Hit_X, Hit_Y, Hit_Z, Hit_E, energy_threshold, use_log_energy)
        features, vectors, mask = pad_particles(features, vectors, mask, max_num_hits, use_log_energy)
        
        all_features.append(features)
        all_vectors.append(vectors)
        all_masks.append(mask)
        all_sumE.append(sumE_norm)  # 保存归一化的总能量
        all_truth_ke.append(Truth_KE[0])
        valid_indices.append(i)
    
    if not all_features:
        print("❌ 没有有效事件")
        file.Close()
        return None
    
    print(f"✅ 有效事件数: {len(all_features):,}")
    
    # 转换为tensor
    all_features = torch.from_numpy(np.stack(all_features)).float()
    all_vectors = torch.from_numpy(np.stack(all_vectors)).float()
    all_masks = torch.from_numpy(np.stack(all_masks)).float()
    all_sumE = torch.tensor(all_sumE, dtype=torch.float32)  # (N,) - 归一化的总能量
    all_truth_ke = np.array(all_truth_ke)
    
    # 清理NaN和Inf
    all_features = torch.nan_to_num(all_features, nan=0.0, posinf=1.0, neginf=-1.0)
    all_vectors = torch.nan_to_num(all_vectors, nan=0.0, posinf=1e6, neginf=-1e6)
    all_sumE = torch.nan_to_num(all_sumE, nan=0.0, posinf=1e6, neginf=-1e6)
    
    print("🔮 进行模型预测...")
    predictions = []
    
    # 批量预测
    with torch.no_grad():
        for i in tqdm(range(0, len(all_features), batch_size), desc="Predicting"):
            batch_features = all_features[i:i+batch_size].to(device)
            batch_vectors = all_vectors[i:i+batch_size].to(device)
            batch_masks = all_masks[i:i+batch_size].to(device)
            batch_sumE = all_sumE[i:i+batch_size].to(device)  # 总能量
            
            batch_pred = model(batch_features, batch_vectors, batch_masks, sumE=batch_sumE)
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
    parser.add_argument('--model', type=str, default='../output_ihep/best_model.pth',
                        help='模型文件路径（默认: ./output_calopart/best_model.pth）')
    parser.add_argument('--output', type=str, default=None,
                        help='输出ROOT文件路径（可选，默认自动生成）')
    parser.add_argument('--batch_size', type=int, default=32, help='批处理大小（默认32）')
    parser.add_argument('--max_num_hits', type=int, default=128, help='最大粒子数（默认128，需与训练时一致）')
    parser.add_argument('--energy_threshold', type=float, default=0.5, help='能量阈值（MeV，默认0.5）')
    parser.add_argument('--max_events', type=int, default=None, help='最大处理事件数（默认处理所有事件）')
    parser.add_argument('--embed_dim', type=int, default=128, help='Embedding维度（默认128，需与训练时一致）')
    parser.add_argument('--num_heads', type=int, default=8, help='注意力头数（默认8，需与训练时一致）')
    parser.add_argument('--num_layers', type=int, default=4, help='Transformer层数（默认4，需与训练时一致）')
    parser.add_argument('--input_dim', type=int, default=None, help='输入特征维度（默认自动检测，需与训练时一致）')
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
    
    print("🚀 开始CaloParT模型推理...")
    print(f"📁 输入文件: {args.input}")
    print(f"🤖 模型文件: {args.model}")
    print(f"📊 批处理大小: {args.batch_size}")
    print(f"🔧 设备: {device}")
    print("=" * 60)
    
    # 加载模型（自动检测参数）
    model, use_log_energy = load_model(
        args.model, device, 
        input_dim=args.input_dim,  # None表示自动检测
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        max_hits=args.max_num_hits
    )
    
    # 进行预测
    output_file = process_root_file(
        args.input, model, args.output, args.batch_size,
        max_num_hits=args.max_num_hits,
        energy_threshold=args.energy_threshold,
        max_events=args.max_events,
        device=device,
        use_log_energy=use_log_energy
    )
    
    if output_file:
        print(f"\n🎉 推理完成!")
        print(f"📄 输出文件: {output_file}")
    else:
        print(f"\n❌ 推理失败!")


if __name__ == "__main__":
    main()

