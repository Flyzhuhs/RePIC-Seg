#from network.losses.rml_loss import rml_loss  # RML损失函数（一致性间隔损失）

import pytorch_lightning as pl
#from pytorch_lightning.callbacks import ModelCheckpoint
from tools.cfg import py2cfg
import os
import torch
import datetime, os#加的
from torch import nn
import cv2
import numpy as np
import argparse
from pathlib import Path
from tools.metric import Evaluator
#from pytorch_lightning.loggers import CSVLogger,WandbLogger
import random
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
#from pytorch_lightning.callbacks import Callback
from pytorch_lightning.callbacks import ModelCheckpoint, Callback
import os
import torch.nn.functional as F




def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, help="Path to the config.", required=True)
    arg("-o", "--output_dir", type=str, default="loveda_train", help="Output directory for logs/checkpoints")
    #存储训练权重加的
    return parser.parse_args()

import pytorch_model_summary
from torchinfo import summary
import torchsummary

class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net

        self.loss = config.loss

        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)

    def forward(self, x):
        """
        前向传播（用于推理和验证）
        
        Args:
            x: 输入图像 [B, 3, H, W]
        
        Returns:
            seg_pre: 分割预测 [B, num_classes, H, W]
        """
        seg_pre = self.net(x)
        # 如果返回tuple（包含relic_info），只取分割输出
        if isinstance(seg_pre, tuple):
            seg_pre = seg_pre[0]
        return seg_pre

    def training_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']

        mask = mask.long()  # ✅ 确保标签类型正确
        # 允许 ignore_index（例如 7 或 255）
        valid_mask = mask != self.config.ignore_index
        if valid_mask.any():
            assert mask[valid_mask].min() >= 0 and mask[valid_mask].max() < self.config.num_classes, \
                f"Label out of range (excluding ignore_index={self.config.ignore_index}): " \
                f"min={mask[valid_mask].min()} max={mask[valid_mask].max()} num_classes={self.config.num_classes}"
            
        # ==================== 网络前向传播 ====================
        outputs = self.net(img)
        
        # 处理模型输出：可能是单个tensor或包含relic_info的tuple
        if isinstance(outputs, tuple) and len(outputs) == 2:
            pred, relic_info = outputs
        else:
            pred = outputs
            #relic_info = None

        # ==================== 计算主损失（CE + Dice）====================
        loss_ce_dice = self.loss(pred, mask)
        loss = loss_ce_dice
        

        # ==================== 计算预测掩码用于评估 ====================
        pre_mask = nn.Softmax(dim=1)(pred)
        pre_mask = pre_mask.argmax(dim=1)
        
        for i in range(mask.shape[0]):
            self.metrics_train.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        # ==================== 记录训练日志 ====================
        self.log("train_loss_ce_dice", loss_ce_dice, on_step=True, prog_bar=True)
        #self.log("train_loss_rml", loss_rml, on_step=True, prog_bar=True)
        self.log("train_loss_total", loss, on_step=True, prog_bar=True)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        if (batch_idx + 1) == len(self.train_dataloader()):
            self.print(f"[Debug] Epoch {self.current_epoch:03d} | "
                       f"CE+Dice={loss_ce_dice.item():.4f}")


        return {"loss": loss}

    def on_train_epoch_end(self):
        if 'vaihingen' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'potsdam' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'whubuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'massbuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'cropland' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        else:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union())
            F1 = np.nanmean(self.metrics_train.F1())

        OA = np.nanmean(self.metrics_train.OA())
        iou_per_class = self.metrics_train.Intersection_over_Union()
        eval_value = {'train_mIoU': mIoU,
                      'train_F1': F1,
                      'train_OA': OA}
        print('train:', eval_value)

        iou_value = {}
        for class_name, iou in zip(self.config.classes, iou_per_class):
            iou_value[class_name] = iou
        print(iou_value)
        self.metrics_train.reset()
        log_dict = {'train_mIoU': mIoU, 'train_F1': F1, 'train_OA': OA}
        self.log_dict(log_dict, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']
        
        # 验证时只使用预测输出，忽略relic_info
        prediction = self.forward(img)
        if isinstance(prediction, tuple):
            prediction = prediction[0]  # 只取分割输出
        
        pre_mask = nn.Softmax(dim=1)(prediction)
        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_val.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        loss_val = self.loss(prediction, mask)
        # ✅ 记录验证损失
        self.log("val_loss", loss_val, on_step=False, on_epoch=True, prog_bar=True)
        return {"loss_val": loss_val}

    def on_validation_epoch_end(self):
        if 'vaihingen' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'potsdam' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'whubuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'massbuilding' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'cropland' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        else:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union())
            F1 = np.nanmean(self.metrics_val.F1())

        OA = np.nanmean(self.metrics_val.OA())
        iou_per_class = self.metrics_val.Intersection_over_Union()

        eval_value = {'val_mIoU': mIoU,
                      'val_F1': F1,
                      'val_OA': OA}
        print('val:', eval_value)
        iou_value = {}
        for class_name, iou in zip(self.config.classes, iou_per_class):
            iou_value[class_name] = iou
        print(iou_value)

        self.metrics_val.reset()
        log_dict = {'val_mIoU': mIoU, 'val_F1': F1, 'val_OA': OA}
        self.log_dict(log_dict, prog_bar=True)

    def configure_optimizers(self):
        optimizer = self.config.optimizer
        lr_scheduler = self.config.lr_scheduler

        return [optimizer], [lr_scheduler]

    def train_dataloader(self):

        return self.config.train_loader

    def val_dataloader(self):

        return self.config.val_loader

# ================= 自定义回调：从第15轮开始保存每轮权重 =================
class EpochSelectiveSaver(Callback):
    def __init__(self, save_dir: str, start_epoch: int = 2):
        super().__init__()
        self.save_dir = save_dir
        self.start_epoch = start_epoch

    def on_train_epoch_end(self, trainer, pl_module):
        # 当前 epoch（人类计数）：+1
        epoch = trainer.current_epoch + 1
        if epoch < self.start_epoch:
            return

        # 找到 checkpoint 目录（优先取你设置的 ModelCheckpoint.dirpath）
        ckpt_dir = None
        if getattr(trainer, "checkpoint_callbacks", None):
            # 取第一个 ModelCheckpoint 的 dirpath
            ckpt_dir = trainer.checkpoint_callbacks[0].dirpath
        if ckpt_dir is None:
            ckpt_dir = self.save_dir  # 兜底：直接写到时间目录

        ckpt_dir = self.save_dir  # 强制写入你指定的目录
        os.makedirs(ckpt_dir, exist_ok=True)
        filename = os.path.join(ckpt_dir, f"best_{epoch:02d}epoch.ckpt")
        trainer.save_checkpoint(filename)
        print(f"✅ Saved checkpoint: {filename}")

# training
def main():
    args = get_args()
    config = py2cfg(args.config_path)
    seed_everything(42)

     # ==== 新增部分：生成带时间戳的保存目录 ====
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # 根据 log_name 自动判断数据集名称
    if 'potsdam_copy' in config.log_name:
        dataset_name = 'potsdam_copy_train'
    elif 'potsdam' in config.log_name:
        dataset_name = 'potsdam_train'
    elif 'vaihingen' in config.log_name:
        dataset_name = 'vaihingen_train'
    elif 'uavid' in config.log_name:
        dataset_name = 'uavid_train'
    elif 'loveda' in config.log_name:
        dataset_name = 'loveda_train'
    else:
        dataset_name = 'train_output'  # 默认目录
    save_dir = os.path.join(dataset_name, current_time)
    os.makedirs(save_dir, exist_ok=True)
    #=========================================
    checkpoint_callback = ModelCheckpoint(save_top_k=config.save_top_k, monitor=config.monitor,
                                          save_last=config.save_last, mode=config.monitor_mode,
                                          #dirpath=config.weights_path,
                                          dirpath=save_dir,#改的
                                          filename=config.weights_name)
    # logger = [CSVLogger('logs', name=config.log_name),WandbLogger(name=config.wandb_name,save_dir=config.wand_dir,project=config.wandb_project)]

    #logger = CSVLogger('logs', name=config.log_name)
    # 定义 TensorBoard + CSV Logger========================================
        # ==== 日志系统（最终稳定版）====
    # 使用绝对路径，防止 tensorboard 父目录不存在
    log_root = os.path.abspath(save_dir)
    os.makedirs(log_root, exist_ok=True)

    # TensorBoard Logger
    tb_logger = TensorBoardLogger(
        save_dir=log_root,     # 这里必须是根目录
        name="tensorboard",    # Lightning 会自动创建 tensorboard/version_0
        default_hp_metric=False
    )

    # CSV Logger
    csv_logger = CSVLogger(
        save_dir=log_root,
        name="csv"
    )

    loggers = [tb_logger, csv_logger]

    #=================================================================
    model = Supervision_Train(config)
    if config.pretrained_ckpt_path:
        model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)

    trainer = pl.Trainer(devices=config.gpus, max_epochs=config.max_epoch, accelerator='gpu',
                         check_val_every_n_epoch=config.check_val_every_n_epoch,
                         #callbacks=[checkpoint_callback],
                         logger=loggers,
                         callbacks=[checkpoint_callback, EpochSelectiveSaver(save_dir)], # 👈 加上我们自定义的回调
                        )
    trainer.fit(model=model, ckpt_path=config.resume_ckpt_path)


if __name__ == "__main__":
   main()
