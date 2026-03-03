import torch
from torch.utils.data import DataLoader
from network.losses import *
from network.datasets.vaihingen_dataset import *
from network.models.repic import DynamicDictionaryLearning 
from catalyst.contrib.nn import Lookahead
from catalyst import utils

# training hparam
max_epoch = 35
ignore_index = len(CLASSES)
train_batch_size = 4
val_batch_size = 4
lr = 1e-4
weight_decay = 0.01
backbone_lr = 1e-3
backbone_weight_decay = 1e-2
num_classes = len(CLASSES)
token_length=num_classes
classes = CLASSES

# RML损失函数参数（Reciprocal Margin Loss）
lambda_rml = 0.0001  # RML损失的权重，可根据训练效果调整（建议范围：0.0001-0.01）
rml_margin = 0.2  # 间隔超参数，控制正类与负类一致性之间的最小差异
rml_use_temperature = False  # 是否使用温度缩放（平滑版本），默认False使用标准margin loss
rml_temperature = 1.0  # 温度参数，仅在use_temperature=True时使用

# Top-r 局部残差注入参数
top_ratio = 0.5  # Top-r 比例，选择 top 50% 的原型进行残差注入

test_time_aug = 'd4'
output_mask_dir, output_mask_rgb_dir = None, None
weights_name = "repic"
weights_path = "vaihingen_train/2025-11-16_12-31-05"
test_weights_name = "repic"
log_name = 'vaihingen/{}'.format(weights_name)
monitor = 'val_F1'
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None # the path for the pretrained model weight
gpus = [0]  # default or gpu ids:[0] or gpu nums: 2, more setting can refer to pytorch_lightning
resume_ckpt_path = None #"checkpoints/potsdam/delta-0817l0.8lr/delta-0817l0.8lr.ckpt"  # whether continue training with the checkpoint, default None
strategy = None

#  define the network
net = DynamicDictionaryLearning(
    model="convnext_base",
    token_length=token_length,
    l=3,
    top_ratio=top_ratio  # 传入 Top-r 比例参数
)


# define the loss
loss = UnetFormerLoss(ignore_index=ignore_index)
use_aux_loss = True

# define the dataloader

# define the dataloader

train_dataset = VaihingenDataset(data_root='data/vaihingen/train', mode='train',
                                 mosaic_ratio=0.25, transform=train_aug)

val_dataset = VaihingenDataset(transform=val_aug)
test_dataset = VaihingenDataset(data_root='data/vaihingen/test',
                                transform=test_aug)

train_loader = DataLoader(dataset=train_dataset,
                          batch_size=train_batch_size,
                          num_workers=4,
                          pin_memory=True,
                          shuffle=True,
                          drop_last=True)

val_loader = DataLoader(dataset=val_dataset,
                        batch_size=val_batch_size,
                        num_workers=4,
                        shuffle=False,
                        pin_memory=True,
                        drop_last=False)

# define the optimizer
base_optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epoch, eta_min=1e-6)

