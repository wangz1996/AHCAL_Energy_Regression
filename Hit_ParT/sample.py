#!/usr/bin/env python
# coding: utf-8
"""
生成量能器训练数据样本
直接从ROOT文件读取原始数据，转换为粒子集合格式，用于ParticleTransformer训练
"""

import torch
import numpy as np
import os
import argparse
import array
from tqdm import tqdm

# 尝试导入ROOT，如果失败则提示
try:
    import ROOT
    HAS_ROOT = True
except ImportError:
    print("⚠️  ROOT未安装，请安装PyROOT")
    HAS_ROOT = False


def normalize_energy(E, min_val=1000.0, max_val=120000.0):
    """能量归一化"""
    return (E - min_val) / (max_val - min_val)


def normalize_energy_sum(sumE_MeV):
    """归一化能量总和到[0,1]范围 - 与Hit_ParNet和Hit_CNN保持一致"""
    # 使用与Hit_ParNet相同的归一化方法
    return sumE_MeV / 2200.0


def normalize_hit(E):
    """击中能量归一化到[0,1]范围 - 与Hit_ParNet和Hit_CNN保持一致"""
    # Hit能量使用240来归一化（与Hit_ParNet/sample/gen.py保持一致）
    return E / 240.0


def hits_to_particles(Hit_X, Hit_Y, Hit_Z, Hit_E, energy_threshold=0.5):
    """
    将ROOT文件中的hit数据转换为粒子集合
    
    Args:
        Hit_X, Hit_Y, Hit_Z: ROOT vector<double>，hit的位置
        Hit_E: ROOT vector<double>，hit的能量（MeV）
        energy_threshold: 能量阈值，低于此值的hit将被忽略（MeV）
    
    Returns:
        features: (num_hits, feature_dim) 粒子特征
        vectors: (num_hits, 4) 四向量 [px, py, pz, E]
        mask: (num_hits,) 掩码
    """
    hits = []
    
    # 归一化位置的范围（基于量能器尺寸）
    # 根据create_voxel_data中的范围：
    # x: [-342.551, -342.551+40.3*17] = [-342.551, 342.549]
    # y: [-340.557, -340.557+40.3*17] = [-340.557, 344.543]
    # z: [0, 30*39] = [0, 1170]
    x_min, x_max = -342.551, 342.549
    y_min, y_max = -340.557, 344.543
    z_min, z_max = 0.0, 1170.0
    
    # 提取特征：只使用 xyze
    for i in range(Hit_E.size()):
        energy = Hit_E[i]
        if energy <= energy_threshold:
            continue
        
        x, y, z = Hit_X[i], Hit_Y[i], Hit_Z[i]
        
        # 归一化能量（用于特征）
        normalized_energy = normalize_hit(energy)
        
        # 归一化位置
        norm_x = (x - x_min) / (x_max - x_min) if (x_max - x_min) > 0 else 0.5
        norm_y = (y - y_min) / (y_max - y_min) if (y_max - y_min) > 0 else 0.5
        norm_z = (z - z_min) / (z_max - z_min) if (z_max - z_min) > 0 else 0.0
        
        # 只使用 xyze 作为特征
        # 位置归一化：确保在[0,1]范围内
        norm_x = np.clip(norm_x, 0.0, 1.0)
        norm_y = np.clip(norm_y, 0.0, 1.0)
        norm_z = np.clip(norm_z, 0.0, 1.0)
        
        # 特征：归一化x坐标 + 归一化y坐标 + 归一化z坐标 + 归一化能量
        features = [
            norm_x,  # 归一化x位置
            norm_y,  # 归一化y位置
            norm_z,  # 归一化z位置（层）
            normalized_energy,  # 归一化能量
        ]
        
        # 验证特征是否包含NaN或Inf
        features_array = np.array(features, dtype=np.float32)
        if not np.all(np.isfinite(features_array)):
            # 清理NaN和Inf
            features_array = np.nan_to_num(features_array, nan=0.0, posinf=1.0, neginf=-1.0)
            features = features_array.tolist()
        
        # 四向量（使用归一化位置和归一化能量）
        # 这里构造伪四向量，因为量能器hit没有真实的动量方向
        # 使用归一化的xyze，与特征保持一致
        vectors = [
            norm_x,  # px (使用归一化x坐标)
            norm_y,  # py (使用归一化y坐标)
            norm_z,  # pz (使用归一化z坐标)
            normalized_energy,  # E (使用归一化能量)
        ]
        
        hits.append((features, vectors))
    
    if len(hits) == 0:
        # 如果没有hit，返回一个零hit
        features = np.zeros((1, 4), dtype=np.float32)  # 4维特征：xyze
        vectors = np.zeros((1, 4), dtype=np.float32)
        mask = np.array([0], dtype=np.float32)
        return features, vectors, mask
    
    # 转换为numpy数组
    features = np.array([h[0] for h in hits], dtype=np.float32)
    vectors = np.array([h[1] for h in hits], dtype=np.float32)
    mask = np.ones(len(hits), dtype=np.float32)
    
    return features, vectors, mask


def pad_particles(features, vectors, mask, max_num_hits=128):
    """
    将粒子集合填充到固定长度
    如果hit数量超过max_num_hits，按原始能量从高到低排序，保留能量最大的前max_num_hits个
    
    Args:
        features: (num_hits, feature_dim)
        vectors: (num_hits, 4)，第3列为原始能量（MeV）
        mask: (num_hits,)
        max_num_hits: 最大粒子数（默认128）
    
    Returns:
        padded_features: (max_num_hits, feature_dim)
        padded_vectors: (max_num_hits, 4)
        padded_mask: (max_num_hits,)
    """
    num_hits = len(features)
    
    if num_hits >= max_num_hits:
        # 截断：保留能量最大的前max_num_hits个
        # 使用原始能量（vectors的第3列，即E）进行排序，更准确
        energy_values = vectors[:, 3]  # 原始能量（MeV）
        sorted_idx = np.argsort(energy_values)[::-1][:max_num_hits]  # 按能量降序排序，取前max_num_hits个
        features = features[sorted_idx]
        vectors = vectors[sorted_idx]
        mask = mask[sorted_idx]
        num_hits = max_num_hits
    else:
        # 填充
        pad_len = max_num_hits - num_hits
        features = np.pad(features, ((0, pad_len), (0, 0)), mode='constant', constant_values=0)
        vectors = np.pad(vectors, ((0, pad_len), (0, 0)), mode='constant', constant_values=0)
        mask = np.pad(mask, (0, pad_len), mode='constant', constant_values=0)
    
    return features, vectors, mask


def process_root_file(input_file, output_file, max_num_hits=128, energy_threshold=0.5, max_events=None):
    """
    处理ROOT文件，将原始hit数据转换为粒子集合格式
    
    Args:
        input_file: 输入的ROOT文件路径
        output_file: 输出的PT文件路径
        max_num_hits: 最大粒子数
        energy_threshold: 能量阈值（MeV）
        max_events: 最大处理事件数（None表示处理所有事件）
    """
    if not HAS_ROOT:
        raise ImportError("需要安装PyROOT才能读取ROOT文件")
    
    print(f"📁 读取ROOT文件: {input_file}")
    file = ROOT.TFile.Open(input_file, "READ")
    tree = file.Get("EventTree")
    
    if tree is None:
        print(f"❌ 未找到EventTree，请检查ROOT文件")
        file.Close()
        return
    
    # 设置分支地址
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
    
    print(f"✅ 总事件数: {n_entries:,}")
    
    # 处理每个事件
    all_features = []
    all_vectors = []
    all_masks = []
    all_targets = []
    all_sumE = []  # 存储归一化的总能量
    
    print(f"🔄 转换为粒子集合格式...")
    for i in tqdm(range(n_entries), desc="Processing"):
        tree.GetEntry(i)
        
        # 计算所有hit的总能量（在限制数量之前）
        total_energy = 0.0
        for j in range(Hit_E.size()):
            if Hit_E[j] > energy_threshold:
                total_energy += Hit_E[j]
        
        # 归一化总能量
        sumE_norm = normalize_energy_sum(total_energy)
        
        # 转换为粒子集合
        features, vectors, mask = hits_to_particles(Hit_X, Hit_Y, Hit_Z, Hit_E, energy_threshold)
        
        # 填充到固定长度
        features, vectors, mask = pad_particles(features, vectors, mask, max_num_hits)
        
        all_features.append(features)
        all_vectors.append(vectors)
        all_masks.append(mask)
        all_targets.append(Truth_KE[0])
        all_sumE.append(sumE_norm)
    
    file.Close()
    
    if len(all_targets) == 0:
        print("❌ 没有有效事件")
        return
    
    # 转换为tensor
    all_features = torch.from_numpy(np.stack(all_features))  # (N, max_num_hits, feature_dim)
    all_vectors = torch.from_numpy(np.stack(all_vectors))  # (N, max_num_hits, 4)
    all_masks = torch.from_numpy(np.stack(all_masks))  # (N, max_num_hits)
    all_targets = torch.tensor(all_targets, dtype=torch.float32)  # (N,)
    all_sumE = torch.tensor(all_sumE, dtype=torch.float32)  # (N,) - 归一化的总能量
    
    # 清理NaN和Inf值
    all_features = torch.nan_to_num(all_features, nan=0.0, posinf=1.0, neginf=-1.0)
    all_vectors = torch.nan_to_num(all_vectors, nan=0.0, posinf=1e6, neginf=-1e6)
    
    # 归一化目标能量（限制范围）
    all_targets = torch.clamp(all_targets, min=1000.0, max=120000.0)
    all_targets_normalized = normalize_energy(all_targets)
    
    # 验证数据
    print(f"📊 数据验证:")
    print(f"   特征范围: [{all_features.min():.4f}, {all_features.max():.4f}]")
    print(f"   特征NaN数量: {torch.isnan(all_features).sum().item()}")
    print(f"   特征Inf数量: {torch.isinf(all_features).sum().item()}")
    print(f"   目标范围: [{all_targets.min():.2f}, {all_targets.max():.2f}] MeV")
    print(f"   目标NaN数量: {torch.isnan(all_targets_normalized).sum().item()}")
    
    # 保存
    output_data = {
        'hit_features': all_features,
        'hit_vectors': all_vectors,
        'hit_mask': all_masks,
        'targets': all_targets_normalized,  # 保存归一化后的目标
        'targets_raw': all_targets,  # 保存原始目标（MeV）
        'sumE': all_sumE,  # 归一化的总能量（所有hit的能量总和）
        'metadata': {
            'source_file': input_file,
            'num_events': len(all_targets),
        },
        'config': {
            'max_num_hits': max_num_hits,
            'energy_threshold': energy_threshold,
            'feature_dim': all_features.shape[-1],
            'energy_range': [1000.0, 120000.0],  # 用于反归一化
        }
    }
    
    print(f"💾 保存到: {output_file}")
    torch.save(output_data, output_file)
    
    print(f"✅ 完成!")
    print(f"  样本数: {len(all_targets):,}")
    print(f"  特征形状: {all_features.shape}")
    print(f"  向量形状: {all_vectors.shape}")
    print(f"  掩码形状: {all_masks.shape}")
    print(f"  总能量形状: {all_sumE.shape}")
    print(f"  总能量范围（归一化）: [{all_sumE.min():.6f}, {all_sumE.max():.6f}]")
    print(f"  目标范围（原始）: [{all_targets.min():.2f}, {all_targets.max():.2f}] MeV")
    print(f"  目标范围（归一化）: [{all_targets_normalized.min():.6f}, {all_targets_normalized.max():.6f}]")


def main():
    parser = argparse.ArgumentParser(description='生成量能器ParticleTransformer训练数据（从ROOT文件）')
    parser.add_argument('--input', type=str, default='/home/wangzhen/CEPC/AHCAL/MC.root', 
                        help='输入的ROOT文件路径（默认: /home/wangzhen/CEPC/AHCAL/MC.root）')
    parser.add_argument('--output', type=str, default='part.pt', 
                        help='输出的PT文件路径（粒子集合格式，默认: part.pt）')
    parser.add_argument('--max_num_hits', type=int, default=128, help='最大粒子数（默认128）')
    parser.add_argument('--energy_threshold', type=float, default=0.5, help='能量阈值（MeV，默认0.5）')
    parser.add_argument('--max_events', type=int, default=None, help='最大处理事件数（默认处理所有事件）')
    
    args = parser.parse_args()
    
    if not HAS_ROOT:
        print("❌ 需要安装PyROOT才能读取ROOT文件")
        print("   请运行: pip install uproot 或安装ROOT")
        return
    
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    # 创建输出目录
    output_dir = os.path.dirname(args.output) if os.path.dirname(args.output) else '.'
    os.makedirs(output_dir, exist_ok=True)
    
    process_root_file(args.input, args.output, args.max_num_hits, args.energy_threshold, args.max_events)


if __name__ == "__main__":
    main()

