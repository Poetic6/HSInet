import argparse
import math
import os

import torch
import torch.nn as nn
from torch import optim

from dataset_one import create_had100_dataloader
from main import Trainer
from model import DirectNetWithCodebook
from utils import init_weights, setup_seed


def build_output_dirs(opt):
    dataset_tag = opt.dataset_name or f"HAD100_{opt.sensor}"
    opt.dataset = dataset_tag
    expr_dir = os.path.join("./checkpoints", dataset_tag)
    os.makedirs(expr_dir, exist_ok=True)

    prefix = (
        f"AET_{opt.mask_type}_bs_{opt.batch_size}_epoch_{opt.epochs}_"
        f"lr_{opt.learning_rate}_img{opt.img_size}"
    )
    train_dir = os.path.join(expr_dir, prefix)
    os.makedirs(train_dir, exist_ok=True)

    model_path = os.path.join(train_dir, "model")
    logs_path = os.path.join(train_dir, "logs")
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(logs_path, exist_ok=True)
    return model_path, logs_path


def parse_gpu_id(gpu_id: int):
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def create_model(opt, band, main_device):
    depth = max(1, math.floor((opt.img_size - 7) / 4))
    net = DirectNetWithCodebook(
        band,
        band,
        nch_ker=opt.nch_ker,
        norm=opt.norm_mode,
        nblk=depth,
        codebook_size=opt.codebook_size,
        codebook_dim=opt.codebook_dim,
        transformer_depth=opt.transformer_depth,
        transformer_heads=opt.transformer_heads,
    ).to(main_device)
    init_weights(net, init_type=opt.init_weight_type, init_gain=opt.init_gain)
    return net


def train_with_had(opt):
    setup_seed(opt.seed)

    main_device = parse_gpu_id(opt.gpu_id)
    model_path, logs_path = build_output_dirs(opt)

    loader_train, band = create_had100_dataloader(opt)

    net = create_model(opt, band, main_device)

    optimizer = optim.Adam(
        net.parameters(),
        lr=opt.learning_rate,
        betas=(0.5, 0.999),
        weight_decay=opt.weight_decay,
    )

    if opt.lossm.lower() == "l1":
        criterion = nn.L1Loss().to(main_device)
    else:
        criterion = nn.MSELoss().to(main_device)

    trainer = Trainer(
        opt=opt,
        model=net,
        criterion=criterion,
        optimizer=optimizer,
        dataloader=loader_train,
        device=main_device,
        model_path=model_path,
        logs_path=logs_path,
    )
    trainer.train()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train DirectNet/Codebook using AETNet HAD100 dataset."
    )
    parser.add_argument("--had_data_path", type=str, default="./data/HAD100Dataset/")
    parser.add_argument("--sensor", type=str, default="aviris_ng")
    parser.add_argument("--mask_type", type=str, default="zero")
    parser.add_argument("--img_size", type=int, default=64)
    parser.add_argument("--input_channel", type=int, default=50)
    parser.add_argument("--start_channel", type=int, default=0)
    parser.add_argument("--train_ratio", type=float, default=1.0)
    parser.add_argument("--dataset_name", type=str, default="HAD100_AETNET")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-6)
    parser.add_argument("--lossm", type=str, default="l1", choices=["l1", "l2"])

    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=60)
    parser.add_argument("--nch_ker", type=int, default=64)
    parser.add_argument("--norm_mode", type=str, default="bnorm", choices=["bnorm", "inorm"])
    parser.add_argument("--init_weight_type", type=str, default="normal")
    parser.add_argument("--init_gain", type=float, default=0.02)

    # codebook params
    parser.add_argument("--codebook_size", type=int, default=64)
    parser.add_argument("--codebook_dim", type=int, default=64)
    parser.add_argument("--transformer_depth", type=int, default=4)
    parser.add_argument("--transformer_heads", type=int, default=8)
    return parser


def main():
    parser = build_parser()
    opt = parser.parse_args()
    train_with_had(opt)


if __name__ == "__main__":
    main()
