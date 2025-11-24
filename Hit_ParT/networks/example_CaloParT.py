import torch
import torch.nn as nn
from weaver.nn.model.ParticleTransformer import ParticleTransformer
from weaver.utils.logger import _logger

'''
量能器能量回归的ParticleTransformer模型
将量能器的hit转换为粒子集合，使用Transformer进行能量回归
'''


class CaloParTWrapper(nn.Module):
    """量能器ParticleTransformer包装器 - 用于能量回归"""
    
    def __init__(self, **kwargs) -> None:
        super().__init__()

        in_dim = kwargs['embed_dims'][-1]
        fc_params = kwargs.pop('fc_params')
        self.for_inference = kwargs['for_inference']

        # 回归头：将Transformer输出映射到单个能量值
        fcs = []
        for out_dim, drop_rate in fc_params:
            fcs.append(nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(drop_rate)))
            in_dim = out_dim
        # 最后一层：回归输出（单个值）
        fcs.append(nn.Linear(in_dim, 1))
        self.fc = nn.Sequential(*fcs)

        # 移除分类相关的参数
        kwargs.pop('num_classes', None)
        kwargs['fc_params'] = None
        self.mod = ParticleTransformer(**kwargs)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'mod.cls_token', }

    def forward(self, points, features, lorentz_vectors, mask):
        # ParticleTransformer输出CLS token
        x_cls = self.mod(features, v=lorentz_vectors, mask=mask)
        # 通过FC层得到能量预测
        output = self.fc(x_cls)
        return output.squeeze(-1)  # (batch_size, 1) -> (batch_size,)


def get_model(data_config, **kwargs):
    """创建模型
    
    Args:
        data_config: 数据配置，包含input_dicts['hit_features']定义的特征列表
        **kwargs: 额外的模型配置参数
    """
    
    cfg = dict(
        input_dim=len(data_config.input_dicts['hit_features']),
        # network configurations
        pair_input_dim=4,
        use_pre_activation_pair=False,
        embed_dims=[128, 512, 128],
        pair_embed_dims=[64, 64, 64],
        num_heads=8,
        num_layers=8,
        num_cls_layers=2,
        block_params=None,
        cls_block_params={'dropout': 0.1, 'attn_dropout': 0.1, 'activation_dropout': 0.1},
        fc_params=[(256, 0.2), (128, 0.2)],  # 回归头：256->128->1
        activation='gelu',
        # misc
        trim=True,
        for_inference=False,
    )
    cfg.update(**kwargs)
    _logger.info('Model config: %s' % str(cfg))

    model = CaloParTWrapper(**cfg)

    model_info = {
        'input_names': list(data_config.input_names),
        'input_shapes': {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        'output_names': ['energy'],
        'dynamic_axes': {**{k: {0: 'N', 2: 'n_' + k.split('_')[0]} for k in data_config.input_names}, **{'energy': {0: 'N'}}},
    }

    return model, model_info


def get_loss(data_config, **kwargs):
    """回归损失函数"""
    return torch.nn.MSELoss()

