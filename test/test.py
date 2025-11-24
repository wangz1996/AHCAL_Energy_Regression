import torch
import numpy as np

# 检查MLP训练数据
print('=== MLP训练数据分析 ===')
mlp_data = torch.load('/home/wangzhen/CEPC/AHCAL/energy/MLP/mlp.pt', map_location='cpu', weights_only=True)
if 'Truth_KE' in mlp_data:
    truth_ke = mlp_data['Truth_KE']
    print(f'MLP数据样本数: {len(truth_ke):,}')
    print(f'MLP能量范围: {truth_ke.min():.2f} - {truth_ke.max():.2f} MeV')
    print(f'MLP能量均值: {truth_ke.mean():.2f} MeV')
    print(f'MLP能量标准差: {truth_ke.std():.2f} MeV')
    
    # 分析10GeV附近的数据
    mask_10gev = (truth_ke >= 9500) & (truth_ke <= 10500)
    print(f'10GeV附近样本数: {mask_10gev.sum():,} ({mask_10gev.sum()/len(truth_ke)*100:.2f}%)')
    
    # 分析低能量数据
    mask_low = truth_ke < 2000
    print(f'<2GeV样本数: {mask_low.sum():,} ({mask_low.sum()/len(truth_ke)*100:.2f}%)')
    
    # 分析高能量数据
    mask_high = truth_ke > 50000
    print(f'>50GeV样本数: {mask_high.sum():,} ({mask_high.sum()/len(truth_ke)*100:.2f}%)')

print()
print('=== CNN混合模型训练数据分析 ===')
# 检查CNN训练数据
import glob
pt_files = glob.glob('/home/wangzhen/CEPC/AHCAL/energy/CNN/cnn.pt')
if pt_files:
    print(f'找到CNN数据文件: {len(pt_files)}个')
    
    # 检查第一个文件
    cnn_data = torch.load(pt_files[0], map_location='cpu', weights_only=True)
    if 'targets' in cnn_data:
        targets = cnn_data['targets']
        print(f'CNN数据样本数: {len(targets):,}')
        print(f'CNN能量范围: {targets.min():.2f} - {targets.max():.2f} MeV')
        print(f'CNN能量均值: {targets.mean():.2f} MeV')
        print(f'CNN能量标准差: {targets.std():.2f} MeV')
        
        # 分析10GeV附近的数据
        mask_10gev = (targets >= 9500) & (targets <= 10500)
        print(f'10GeV附近样本数: {mask_10gev.sum():,} ({mask_10gev.sum()/len(targets)*100:.2f}%)')
        
        # 分析低能量数据
        mask_low = targets < 2000
        print(f'<2GeV样本数: {mask_low.sum():,} ({mask_low.sum()/len(targets)*100:.2f}%)')
        
        # 分析高能量数据
        mask_high = targets > 50000
        print(f'>50GeV样本数: {mask_high.sum():,} ({mask_high.sum()/len(targets)*100:.2f}%)')
else:
    print('未找到CNN数据文件')
