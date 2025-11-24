# CaloParT - 量能器能量回归的ParticleTransformer

基于ParticleTransformer架构的量能器能量回归模型，将量能器的hit转换为粒子集合进行处理。

## 目录结构

```
CaloParT/
├── networks/
│   └── example_CaloParT.py    # 模型定义（支持weaver和简化版本）
├── sample.py                   # 数据生成脚本（将体素转换为粒子集合）
├── train.py                    # 训练脚本
└── README.md                   # 本文件
```

## 使用方法

### 1. 生成训练数据

将体素格式的数据转换为粒子集合格式：

```bash
python sample.py \
    --input /path/to/cnn_100k.pt \
    --output calopart_data.pt \
    --max_num_hits 128 \
    --energy_threshold 0.01
```

参数说明：
- `--input`: 输入的PT文件（体素格式，包含voxels和targets）
- `--output`: 输出的PT文件（粒子集合格式）
- `--max_num_hits`: 最大粒子数（默认128）
- `--energy_threshold`: 能量阈值，低于此值的hit将被忽略（默认0.01）

### 2. 训练模型

```bash
python train.py \
    --data_file calopart_data.pt \
    --batch_size 32 \
    --epochs 100 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --embed_dim 128 \
    --num_heads 8 \
    --num_layers 4
```

参数说明：
- `--data_file`: 粒子集合格式的PT文件
- `--batch_size`: 批大小（默认32）
- `--epochs`: 训练轮数（默认100）
- `--learning_rate`: 学习率（默认1e-4）
- `--weight_decay`: 权重衰减（默认5e-4）
- `--embed_dim`: Embedding维度（默认128）
- `--num_heads`: 注意力头数（默认8）
- `--num_layers`: Transformer层数（默认4）
- `--max_hits`: 最大粒子数（默认128）

## 数据格式

### 输入数据（体素格式）
- `voxels`: (N, 40, 18, 18) - 体素数据
- `targets`: (N,) - 能量目标值

### 输出数据（粒子集合格式）
- `hit_features`: (N, max_hits, 6) - 粒子特征
  - [log(energy), layer/40, x/18, y/18, energy, distance_to_center]
- `hit_vectors`: (N, max_hits, 4) - 四向量 [px, py, pz, E]
- `hit_mask`: (N, max_hits) - 掩码（1=有效，0=填充）
- `targets`: (N,) - 能量目标值

## 模型架构

- **输入投影**: 将6维特征投影到embedding空间
- **Transformer编码器**: 处理粒子集合，学习粒子间关系
- **全局池化**: 聚合所有粒子的信息
- **回归头**: 输出能量预测值

## 注意事项

1. 如果安装了weaver库，可以使用完整的ParticleTransformer
2. 如果未安装weaver，将使用简化的Transformer实现
3. 数据生成时会自动过滤低能量hit（低于threshold）
4. 粒子数不足时会填充，超过max_hits时会截断（保留能量最大的）

