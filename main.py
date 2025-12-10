"""
See more details in papers:
  [1] D. Wang, L. Zhuang, L. Gao, X. Sun, X. Zhao, and A. Plaza, 
      “Sliding Dual-Window-Inspired Reconstruction Network for 
      Hyperspectral Anomaly Detection,” IEEE Trans. Geosci. Remote Sens., 
      vol. 62, 2024, Art. no. 5504115. DOI: 10.1109/TGRS.2024.3351179
      URL: https://ieeexplore.ieee.org/abstract/document/10400466

-----------------------------------------------------------------------
Copyright (January, 2024):  
            Degang Wang (wangdegang20@mails.ucas.ac.cn)
            Lina Zhuang (zhuangln@aircas.ac.cn)
            Lianru Gao (gaolr@aircas.ac.cn)
            Xu Sun (sunxu@aircas.ac.cn)
            Xiaobin Zhao (xiaobinzhao@bit.edu.cn)
            Antonio Plaza (aplaza@unex.es)

DirectNet is distributed under the terms of the GNU General Public License 2.0.

Permission to use, copy, modify, and distribute this software for
any purpose without fee is hereby granted, provided that this entire
notice is included in all copies of any software which is or includes
a copy or modification of this software and in all copies of the
supporting documentation for such software.
This software is being provided "as is", without any express or
implied warranty. In particular, the authors do not make any
representation or warranty of any kind concerning the merchantability
of this software or its fitness for any particular purpose.
---------------------------------------------------------------------
"""

import argparse

#from model import DirectNet
from model import DirectNet, DirectNetWithCodebook
from dataset import DirectNetData
from utils import get_auc, setup_seed, TensorToHSI, init_weights
from datetime import datetime

import torch
from torch import optim
import torch.nn as nn
import scipy.io as sio
from torch.utils.tensorboard import SummaryWriter
import os
import numpy as np
import time


class Trainer(object):
    '''
    Trains a model
    '''
    def __init__(self, 
                opt,
                model,
                criterion,
                optimizer,
                dataloader,
                device,
                model_path: str,
                logs_path: str,
                save_freq: int=1,  #50
                scheduler = None):
        '''
        Trains a PyTorch `nn.Module` object provided in `model`
        on training sets provided in `dataloader`
        using `criterion` and `optimizer`.
        Saves model weight snapshots every `save_freq` epochs and saves the
        weights at the end of training.
        Parameters
        ----------
        model : torch model object, with callable `forward` method.
        criterion : callable taking inputs and targets, returning loss.
        optimizer : torch.optim optimizer.
        dataloader : train dataloaders.
        model_path : string. output path for model.
        logs_path : string. output path for log.
        save_freq : integer. Number of epochs between model checkpoints. Default = 50.
        scheduler : learning rate scheduler.
        '''
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.dataloader = dataloader
        self.device = device
        self.model_path = model_path
        self.logs_path = logs_path
        self.save_freq = save_freq
        self.scheduler = scheduler
        self.opt = opt
        
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
            
        if not os.path.exists(self.logs_path):
            os.makedirs(self.logs_path)
            
        self.log_output = open(f"{self.logs_path}/log.txt", 'w')
        
        self.writer = SummaryWriter(logs_path)
        
        print(self.opt)
        print(self.opt, file=self.log_output)
        
    def train_epoch(self) -> None:
        # Run a train phase for each epoch
        self.model.train(True)
        loss_train = []

        for i, data in enumerate(self.dataloader):
            
            label = data['label'].to(self.device)
            input = data['input'].to(self.device)
            mask = data['mask'].to(self.device)

            # 清除梯度
            self.optimizer.zero_grad()

            # forward net
            #if isinstance(self.model, DirectNetWithCodebook):
            # 检查模型是否为DirectNetWithCodebook或其包装器
            is_codebook_model = isinstance(self.model, DirectNetWithCodebook)

            if is_codebook_model:
                output, codebook_loss = self.model(input)
                reconstruction_loss = self.criterion(output * (1 - mask), label * (1 - mask))
                # 添加codebook损失
                if codebook_loss.dim() > 0:
                    codebook_loss = codebook_loss.mean()
                loss = reconstruction_loss + codebook_loss
            else:
                output = self.model(input)
                loss = self.criterion(output * (1 - mask), label * (1 - mask))

            # 常规反向传播和优化
            loss.backward()
            self.optimizer.step()
            
            # get losses
            loss_train += [loss.item()]
            
            print("iter: " + str(i)
                  + "\tTrain Loss:" + str(round(np.mean(loss_train), 4)))
            
            print("iter: " + str(i)
                  + "\tTrain Loss:" + str(round(np.mean(loss_train), 4)), file = self.log_output)
            
        # ============ TensorBoard logging ============#
        # Log the scalar values
        info = {
            'Loss_train': np.mean(loss_train)
            }
        for tag, value in info.items():
            self.writer.add_scalar(tag, value, self.epoch + 1)
            
        # Saving model
        if ((self.epoch + 1) % self.save_freq == 0):
            torch.save(self.model.state_dict(), os.path.join(self.model_path, 'DirectNet' + '_' + self.opt.dataset + '_' + str(self.epoch + 1) + '.pkl'))

    def train(self) -> nn.Module:
        for epoch in range(self.opt.epochs):
            self.epoch = epoch
            print('-' * 50)
            print('Epoch {}/{}'.format(epoch + 1, self.opt.epochs))
            print('Epoch {}/{}'.format(epoch + 1, self.opt.epochs), file = self.log_output)
            print('-' * 50)
            # run training epoch
            self.train_epoch()
            if self.scheduler is not None:
                self.scheduler.step()
        return self.model
       
         
def train_model(opt):
    
    DB = opt.dataset
    
    expr_dir = os.path.join('./checkpoints/', DB)
    if not os.path.exists(expr_dir):
        os.makedirs(expr_dir)

    # 判断是否使用 codebook
    codebook_flag = '_cb_' if opt.use_codebook else '_nocb_'
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = 'DirectNet_' + str(opt.dataset) + '_batch_size_' + str(opt.batch_size) + '_epoch_' + str(opt.epochs)  + codebook_flag + timestamp

    trainfile = os.path.join(expr_dir, prefix)
    if not os.path.exists(trainfile):
        os.makedirs(trainfile)
    
    # Device
    device = torch.device('cuda:{}'.format(opt.gpu_ids)) if torch.cuda.is_available() else torch.device('cpu')

    # Directories for storing model and loss
    model_path = os.path.join(trainfile, 'model')
    
    logs_path = os.path.join(trainfile, './logs')

    setup_seed(opt.seed)
    
    loader_train, band = DirectNetData(opt)

    # Choose model based on whether to use codebook
    if opt.use_codebook:
        net = DirectNetWithCodebook(
            band, band,
            nch_ker=opt.nch_ker,
            norm=opt.norm_mode,
            nblk=((opt.win_out - 7) // 4),
            codebook_size=opt.codebook_size,
            codebook_dim=opt.codebook_dim,
            transformer_depth=opt.transformer_depth,
            transformer_heads=opt.transformer_heads
        ).to(device)
        if opt.freeze_codebook:
            for name, p in net.named_parameters():
                if "quantize" in name:
                    p.requires_grad = False
    else:
        net = DirectNet(band, band, nch_ker=opt.nch_ker, norm=opt.norm_mode, nblk=((opt.win_out - 7) // 4)).to(device)

    # Initialize / load pretrained weights
    if opt.pretrained_path:
        state_dict = torch.load(opt.pretrained_path, map_location=device)
        current_state = net.state_dict()
        filtered_state = {
            k: v for k, v in state_dict.items()
            if k in current_state and v.shape == current_state[k].shape
        }
        missing = [k for k in current_state.keys() if k not in filtered_state]
        skipped = [k for k in state_dict.keys() if k not in filtered_state]
        current_state.update(filtered_state)
        net.load_state_dict(current_state, strict=False)
        print(f"Loaded pretrained weights from {opt.pretrained_path}")
        if skipped:
            print(f"Skipped keys (shape mismatch or not found): {len(skipped)}")
        if missing:
            print(f"Missing keys initialized freshly: {len(missing)}")
    else:
        init_weights(net, init_type=opt.init_weight_type, init_gain=opt.init_gain)


    # Define Optimizers and Loss
    trainable_params = [p for p in net.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=opt.learning_rate, betas=(0.5, 0.999), weight_decay=opt.weight_decay)
    scheduler_net = None

    if opt.lossm.lower() == 'l1':
        criterion = nn.L1Loss().to(device)  # Regression loss: L1
    elif opt.lossm.lower() == 'l2':
    #     criterion = nn.MSELoss().to(device)  # Regression loss: L2
    #
    # if torch.cuda.is_available():
    #     print('Model moved to CUDA compute device.')
    # else:
    #     print('No CUDA available, running on CPU!')
        criterion = nn.MSELoss().to(device)

    # Training
    t_begin = time.time()
    trainer = Trainer(opt,
                      net,
                      criterion,
                      optimizer,
                      loader_train,
                      device,
                      model_path,
                      logs_path,
                      scheduler=scheduler_net)
    trainer.train()
    t_end = time.time()
    print('Time of training-{}s'.format((t_end - t_begin)))


def predict(opt):

    DB = opt.dataset

    trainfile = opt.model_path

    # 时间戳（用于命名输出或日志）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 是否使用 codebook 的标志
    codebook_flag = '_cb' if opt.use_codebook else '_nocb'

    # 生成实验前缀（可用于输出文件夹命名）
    prefix = (
            'DirectNet'
            + '_batch_size_' + str(opt.batch_size)
            + '_epoch_' + str(opt.epochs)
            + codebook_flag
            + '_'
            + timestamp
    )

    model_path = os.path.join(trainfile, 'model')
    res_dir = os.path.join('./result/', DB)
    expr_dirs = os.path.join(res_dir, prefix)
    if not os.path.exists(expr_dirs):
        os.makedirs(expr_dirs)

    log_output = open(f"{expr_dirs}/log.txt", 'w')

    model_weights = os.path.join(model_path, 'DirectNet' + '_' + opt.dataset + '_' + str(opt.epochs) + '.pkl')

    # test datalodar
    data_dir = './data/'
    image_file = data_dir + opt.dataset + '.mat'

    input_data = sio.loadmat(image_file)
    image = input_data['data']
    image = image.astype(np.float32)
    gt = input_data['map']
    gt = gt.astype(np.float32)

    band = image.shape[2]

    test_data = np.expand_dims(image, axis=0)
    loader_test = torch.from_numpy(test_data.transpose(0,3,1,2)).type(torch.FloatTensor)

    # Device
    device = torch.device(f'cuda:{opt.gpu_ids}') if torch.cuda.is_available() else torch.device('cpu')


    # Choose model based on whether to use codebook
    if opt.use_codebook:
        net = DirectNetWithCodebook(
            band, band,
            nch_ker=opt.nch_ker,
            norm=opt.norm_mode,
            nblk=((opt.win_out - 7) // 4),
            codebook_size=opt.codebook_size,
            codebook_dim=opt.codebook_dim,
            transformer_depth=opt.transformer_depth,
            transformer_heads=opt.transformer_heads
        ).to(device)
    else:
    #     net = DirectNet(band, band, nch_ker=opt.nch_ker, norm=opt.norm_mode, nblk=((opt.win_out - 7) // 4)).to(device)
    # net.load_state_dict(torch.load(model_weights, map_location = f'cuda:{opt.gpu_ids}'))
    #
        net = DirectNet(band, band, nch_ker=opt.nch_ker, norm=opt.norm_mode, nblk=((opt.win_out - 7) // 4)).to(device)


    # Load model weights
    map_location = device

    #net.load_state_dict(torch.load(model_weights, map_location=map_location))
    # 加载模型权重
    state_dict = torch.load(model_weights, map_location=map_location)

    # 加载处理后的权重
    net.load_state_dict(state_dict)
    print("模型权重加载成功！")

    t_begin = time.time()

    net.eval()
    img_old = loader_test

    # 对于codebook模型，使用更小的批量大小
    is_codebook_model = isinstance(net, DirectNetWithCodebook)

    if is_codebook_model:
        # codebook模型需要更小的批量大小
        batch_size = opt.predict_batch_size if opt.predict_batch_size is not None else 1
        print(f"检测到Codebook模型，使用批量大小={batch_size}以减少内存使用")
    else:
        # 标准模型可以使用较大的批量大小
        batch_size = opt.predict_batch_size if opt.predict_batch_size is not None else 1

    # 分批处理大数据
    num_samples = loader_test.shape[0]
    num_batches = (num_samples + batch_size - 1) // batch_size  # 向上取整

    # 创建输出张量
    if is_codebook_model:
        # 先处理一个小批量以获取输出形状
        with torch.no_grad():
            # 确保只使用一个样本进行形状推断
            temp_output, _ = net(loader_test[:1].to(device))
        output_shape = list(temp_output.shape)
        output_shape[0] = num_samples  # 更新批量大小
        img_new = torch.zeros(output_shape, device='cpu')
    else:
        # 先处理一个小批量以获取输出形状
        with torch.no_grad():
            temp_output = net(loader_test[:1].to(device))
        output_shape = list(temp_output.shape)
        output_shape[0] = num_samples  # 更新批量大小
        img_new = torch.zeros(output_shape, device='cpu')

    # 分批处理
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, num_samples)

        print(f"处理批次 {i + 1}/{num_batches} (样本 {start_idx + 1}-{end_idx}/{num_samples})...")

        # 将当前批次数据移到GPU
        batch_data = loader_test[start_idx:end_idx].to(device)

        # 在处理前清理GPU内存
        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

        # 处理当前批次
        with torch.no_grad():  # 禁用梯度计算以节省内存
            if is_codebook_model:
                batch_output, _ = net(batch_data)  # 忽略codebook损失
            else:
                batch_output = net(batch_data)

        # 将结果存储到CPU内存中
        img_new[start_idx:end_idx] = batch_output.cpu()

        # 清理GPU内存
        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    HSI_old = TensorToHSI(img_old)
    HSI_new = TensorToHSI(img_new)

    auc, detectmap = get_auc(HSI_old, HSI_new, gt)

    t_end = time.time()

    print("AUC: " + str(auc))
    print("AUC: " + str(auc), file = log_output)

    print('Time of testing-{}s'.format((t_end - t_begin)))
    print('Time of testing-{}s'.format((t_end - t_begin)), file = log_output)

    sio.savemat(os.path.join(expr_dirs, 'detectmap.mat'), {'detectmap':detectmap})
    sio.savemat(os.path.join(expr_dirs, 'reconstructed_data.mat'), {'reconstructed_data':HSI_new})

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', default=1, type=int)
    #parser.add_argument("--gpu_ids", default=2, type=int, help='gpu ids: e.g. 0 1 2')
    parser.add_argument("--gpu_ids", default='0', type=str, help='gpu ids: e.g. 0,1,2 for multiple gpus')
    parser.add_argument('--model_path', type=str, default=None, help='path to the trained model for prediction')

    parser.add_argument('--command', default='train', type=str, help='action to perform. {train, predict}.')
    parser.add_argument('--batch_size', default=100, type=int, help='batch size')
    parser.add_argument('--predict_batch_size', type=int, default=1,
                        help='batch size for prediction (default: 1 for codebook model)')

    parser.add_argument('--win_out', default=19, type=int, help='outer window size')
    parser.add_argument('--win_in', default=3, type=int, help='inner window size')

    parser.add_argument('--nch_ker', default=64, type=int, help='number of nch_ker')
    parser.add_argument('--norm_mode', choices=['bnorm','inorm'], default='bnorm', help='norm_mode to use')
    parser.add_argument('--init_weight_type', choices=['normal', 'xavier', 'kaiming', 'orthogonal'], default='normal', help='the name of an initialization method: normal | xavier | kaiming | orthogonal')
    parser.add_argument('--init_gain', default=0.02, type=float, help='scaling factor for normal, xavier and orthogonal')

    # Codebook parameters
    parser.add_argument('--use_codebook', action='store_true', help='use codebook lookup transformer')
    parser.add_argument('--codebook_size', default=128, type=int, help='size of the codebook')
    parser.add_argument('--codebook_dim', default=64, type=int, help='dimension of the codebook entries')
    parser.add_argument('--transformer_depth', default=8, type=int, help='depth of the transformer')
    parser.add_argument('--transformer_heads', default=4, type=int, help='number of attention heads in transformer')
    parser.add_argument('--freeze_codebook', action='store_true', help='freeze codebook/vq/transformer params during finetune')
    parser.add_argument('--pretrained_path', type=str, default=None, help='path to pretrained weights (e.g., stage-1 checkpoint)')


    parser.add_argument('--lossm', default='l1', type=str, help='loss function for model training. one of ["l1", "l2"].')
    parser.add_argument('--learning_rate', default=1e-4, type=float, help='learning rate')
    parser.add_argument('--weight_decay', default=1e-5, type=float, help='network parameter regularization')

    parser.add_argument('--epochs', default=5, type=int, help='number of epoch')
    parser.add_argument('--dataset', default='Pavia', type=str, help='dataset to use')

    opt = parser.parse_args()

    if opt.command.lower() == 'train':
        train_model(opt)
    elif opt.command.lower() == 'predict':
        predict(opt)
    return

if __name__ == '__main__':
    main()
