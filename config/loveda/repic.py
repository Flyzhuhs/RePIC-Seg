from torch.utils.data import DataLoader
from network.losses import *
from network.datasets.loveda_dataset import *
from network.models.repic import DynamicDictionaryLearning 
from catalyst.contrib.nn import Lookahead
from catalyst import utils

# training hparam
has_contrastive_loss = False#只保留静态字典时额外加的
use_aux_loss = False#只保留主损失函数加的
max_epoch = 40
ignore_index = len(CLASSES)
train_batch_size = 8
val_batch_size = 8
lr = 8e-5
weight_decay = 0.01
# backbone_lr = 0.001
backbone_weight_decay = 0.01
num_classes = len(CLASSES)
token_length= num_classes
classes = CLASSES

# RML损失函数参数（Reciprocal Margin Loss）
lambda_rml = 0.01  # RML损失的权重，可根据训练效果调整（建议范围：0.0001-0.01）
rml_margin = 0.2  # 间隔超参数，控制正类与负类一致性之间的最小差异
rml_use_temperature = False  # 是否使用温度缩放（平滑版本），默认False使用标准margin loss
rml_temperature = 1.0  # 温度参数，仅在use_temperature=True时使用

# Top-r 局部残差注入参数
top_ratio = 0.5  # Top-r 比例，选择 top 20% 的原型进行残差注入

weights_name = "repic"
weights_path = weights_path = "loveda_train/2025-11-10_23-05-48"#"checkpoints/loveda/{}".format(weights_name)
test_weights_name = "repic"#weights_name 这里改的
log_name = 'loveda/{}'.format(weights_name)
monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None # the path for the pretrained model weight
gpus = [0]  # default or gpu ids:[0] or gpu nums: 2, more setting can refer to pytorch_lightning
resume_ckpt_path = None #"checkpoints/loveda/delta-0817l0.8lr/delta-0817l0.8lr.ckpt"  # whether continue training with the checkpoint, default None

#  define the network
net = DynamicDictionaryLearning(
    model="convnext_base",
    token_length=token_length,
    l=2,
    top_ratio=top_ratio  # 传入 Top-r 比例参数
)

# define the loss
# ✅ 优化1：使用 CE + Dice 组合损失
from network.losses import JointLoss, SoftCrossEntropyLoss, DiceLoss
loss = JointLoss(
    SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
    DiceLoss(mode='multiclass', smooth=0.05, ignore_index=ignore_index, from_logits=True),
    first_weight=1.0,
    second_weight=1.0
)
#use_aux_loss = True 只保留主损失时注释掉的

# define the dataloader

def get_training_transform():
    train_transform = [
        albu.RandomRotate90(p=0.5),
        albu.HorizontalFlip(p=0.5),
        albu.VerticalFlip(p=0.5),
        albu.Normalize()
    ]
    return albu.Compose(train_transform)


def train_aug(img, mask):
    crop_aug = Compose([RandomScale(scale_list=[0.75, 1.0, 1.25, 1.5], mode='value'),
                        SmartCropV1(crop_size=512, max_ratio=0.75, ignore_index=ignore_index, nopad=False)])
    img, mask = crop_aug(img, mask)
    img, mask = np.array(img), np.array(mask)
    aug = get_training_transform()(image=img.copy(), mask=mask.copy())
    img, mask = aug['image'], aug['mask']
    return img, mask


train_dataset = LoveDATrainDataset(transform=train_aug, data_root='data/LoveDA/train_val')

val_dataset = loveda_val_dataset

test_dataset = LoveDATestDataset()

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

