import os
import random
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from skimage import transform as sk_transform


class MaskGenerator(object):
    """Random irregular mask generator copied from AETNet."""

    def __init__(self, w=64, h=64, resize=64, sub_w_num=8, sub_h_num=8, dense_rate=0):
        self.w = w
        self.h = h
        self.sub_w_num = sub_w_num
        self.sub_h_num = sub_h_num
        self.target_num_max = sub_w_num * sub_h_num
        self.target_num_range = [1, 32]
        self.dense_rate = dense_rate
        self.resize = resize

    @staticmethod
    def _adjacent_points(img: np.ndarray) -> List[Tuple[int, int]]:
        adj_point_list = []
        move_list = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        m, n = img.shape
        for i in range(m):
            for j in range(n):
                if img[i, j] > 0:
                    for move in move_list:
                        y_idx, x_idx = i + move[0], j + move[1]
                        if 0 <= y_idx <= m - 1 and 0 <= x_idx <= n - 1:
                            if img[y_idx, x_idx] == 0 and (y_idx, x_idx) not in adj_point_list:
                                adj_point_list.append((y_idx, x_idx))
        return adj_point_list

    def _single_random_shape(self, area: int) -> List[Tuple[int, int]]:
        img = np.zeros([19, 19])
        point_num = 1
        img[9, 9] = 1
        point_list = [(0, 0)]
        while point_num < area:
            adj_point_list = self._adjacent_points(img)
            if len(adj_point_list) > 0:
                for point in adj_point_list:
                    if random.random() < 0.5 and point_num < area:
                        img[point] = 1
                        point_list.append((point[0] - 9, point[1] - 9))
                        point_num += 1
        return point_list

    def _single_mask(self, target_num: int = None) -> np.ndarray:
        if target_num is None:
            target_num = random.randint(self.target_num_range[0], self.target_num_range[1])

        pos_list = []
        pos_id_list = list(range(self.sub_w_num * self.sub_h_num))
        random.shuffle(pos_id_list)

        for i in range(target_num):
            w_id, h_id = divmod(pos_id_list[i], self.sub_w_num)
            sub_w = self.w // self.sub_w_num
            sub_h = self.h // self.sub_h_num
            x_pos = random.randint(0, sub_w - 1) + w_id * sub_w
            y_pos = random.randint(0, sub_h - 1) + h_id * sub_h
            pos_list.append((x_pos, y_pos))
        pos_list = np.array(pos_list)

        mask_image = np.ones([self.w, self.h])
        max_area = 20
        min_area = 3
        for i in range(target_num):
            area = random.randint(min_area, max_area)
            single_target_shape = np.array(self._single_random_shape(area))
            single_target_shape[:, 0] = single_target_shape[:, 0] + pos_list[i, 0]
            single_target_shape[:, 1] = single_target_shape[:, 1] + pos_list[i, 1]
            for j in range(single_target_shape.shape[0]):
                if -1 < single_target_shape[j, 0] < self.w and -1 < single_target_shape[j, 1] < self.h:
                    mask_image[int(single_target_shape[j, 0]), int(single_target_shape[j, 1])] = 0
        mask_image = sk_transform.resize(mask_image, (self.resize, self.resize), order=0)
        return mask_image

    def __call__(self, n: int) -> List[np.ndarray]:
        masks = []
        for _ in range(n):
            mask = self._single_mask()
            masks.append(mask.astype("int64"))
        return masks


class HAD100CodebookDataset(Dataset):
    """Wrap AETNet HAD dataset as DirectNet-style label/input/mask."""

    def __init__(
        self,
        dataset_path: str = "./data/HAD100Dataset/",
        sensor: str = "aviris_ng",
        mask_class: str = "zero",
        resize: int = 64,
        start_channel: int = 0,
        channel: int = 50,
        train_ratio: float = 1.0,
    ):
        super().__init__()
        self.dataset_path = dataset_path
        self.sensor = sensor
        self.mask_class = mask_class
        self.resize = resize
        self.start_channel = start_channel
        self.channel = channel
        self.train_ratio = train_ratio
        self.mask_generator = MaskGenerator(resize=self.resize)

        self.train_img, self.paste_img = self._load_dataset_folder()

    def __len__(self) -> int:
        return len(self.train_img)

    def __getitem__(self, idx: int):
        img_path = self.train_img[idx]
        x = np.load(img_path)
        x = x[:, :, self.start_channel : self.start_channel + self.channel]
        x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8) * 2 - 1
        x = x * 0.1

        # geometric augmentations
        x = self._random_rotate(x)
        x = self._random_flip(x)

        mask = self.mask_generator(1)[0]
        mask = np.expand_dims(mask, axis=2)

        x_tensor = self._to_tensor(x)
        mask_tensor = self._to_tensor(mask)
        mask_broadcast = mask_tensor.repeat(self.channel, 1, 1)

        x_masked = self._apply_mask_augmentations(mask_broadcast, x_tensor, img_path)

        return {
            "label": x_tensor,
            "input": x_masked,
            "mask": mask_broadcast,
        }

    def _apply_mask_augmentations(self, mask: torch.Tensor, x: torch.Tensor, img_path: str) -> torch.Tensor:
        mask_complement = 1.0 - mask

        if self.mask_class == "no":
            x_masked = x
        elif self.mask_class == "zero":
            x_masked = mask * x
        elif self.mask_class == "other_sensor":
            paste = np.load(random.choice(self.paste_img))
            paste = paste[:, :, : self.channel]
            paste = (paste - np.min(paste)) / (np.max(paste) - np.min(paste) + 1e-8) * 2 - 1
            paste = paste * 0.1
            paste = self._to_tensor(paste)
            x_masked = mask * x + mask_complement * paste
        elif self.mask_class == "image":
            HSI_name = os.path.basename(img_path).split("_")[0]
            while True:
                paste_path = random.choice(self.train_img)
                paste_HSI_name = os.path.basename(paste_path).split("_")[0]
                if paste_HSI_name != HSI_name:
                    break
            paste = np.load(paste_path)
            paste = paste[:, :, self.start_channel : self.start_channel + self.channel]
            paste = (paste - np.min(paste)) / (np.max(paste) - np.min(paste) + 1e-8) * 2 - 1
            paste = paste * 0.1
            paste = self._to_tensor(paste)
            x_masked = mask * x + mask_complement * paste
        elif self.mask_class == "random":
            paste = torch.from_numpy(
                np.random.rand(*x.shape).astype(np.float32) * 0.2 - 0.1
            )
            x_masked = mask * x + mask_complement * paste
        elif self.mask_class == "sin":
            sin_head = np.pi * np.random.rand(1)
            sin = np.sin(
                np.linspace(sin_head, sin_head + 2 * np.pi, self.channel)
            ).reshape(self.channel, 1, 1)
            paste = torch.from_numpy(
                np.repeat(np.repeat(sin, self.resize, axis=1), self.resize, axis=2).astype(np.float32) * 0.1
            )
            x_masked = mask * x + mask_complement * paste
        elif self.mask_class == "invimage":
            HSI_name = os.path.basename(img_path).split("_")[0]
            while True:
                paste_path = random.choice(self.train_img)
                paste_HSI_name = os.path.basename(paste_path).split("_")[0]
                if paste_HSI_name != HSI_name:
                    break
            paste = np.load(paste_path)
            paste = paste[:, :, self.start_channel : self.start_channel + self.channel]
            paste = paste[:, :, ::-1]
            paste = (paste - np.min(paste)) / (np.max(paste) - np.min(paste) + 1e-8) * 2 - 1
            paste = paste * 0.1
            paste = self._to_tensor(paste)
            x_masked = mask * x + mask_complement * paste
        else:
            raise ValueError(f"Unsupported mask class: {self.mask_class}")
        return x_masked

    def _random_rotate(self, x: np.ndarray) -> np.ndarray:
        angle = random.choice([0, 90, 180, 270])
        return sk_transform.rotate(x, angle)

    def _random_flip(self, x: np.ndarray) -> np.ndarray:
        if random.random() > 0.5:
            x = x[:, ::-1, ...].copy()
        if random.random() > 0.5:
            x = x[::-1, ...].copy()
        return x

    def _load_dataset_folder(self):
        if self.sensor in ("aviris_ng", "all"):
            train_img_dir = os.path.join(self.dataset_path, "train", "aviris_ng")
            paste_img_dir = os.path.join(self.dataset_path, "train", "aviris")
        elif self.sensor == "aviris":
            train_img_dir = os.path.join(self.dataset_path, "train", "aviris")
            paste_img_dir = os.path.join(self.dataset_path, "train", "aviris_ng")
        else:
            train_img_dir = os.path.join(self.dataset_path, "test", "aviris_ng")
            paste_img_dir = os.path.join(self.dataset_path, "train", "aviris")

        train_list = sorted(
            [
                os.path.join(train_img_dir, f)
                for f in os.listdir(train_img_dir)
                if f.endswith(".npy")
            ]
        )
        train_list = train_list[: int(len(train_list) * self.train_ratio)]
        paste_list = sorted(
            [
                os.path.join(paste_img_dir, f)
                for f in os.listdir(paste_img_dir)
                if f.endswith(".npy")
            ]
        )
        if self.sensor == "all":
            train_list = train_list + paste_list
        return train_list, paste_list

    def _to_tensor(self, data: np.ndarray) -> torch.Tensor:
        data = np.transpose(data, (2, 0, 1)).astype(np.float32)
        return torch.from_numpy(data)


def create_had100_dataloader(opt):
    """
    Build dataloader compatible with DirectNet Trainer that reads HAD100 patches.
    """
    dataset = HAD100CodebookDataset(
        dataset_path=opt.had_data_path,
        sensor=opt.sensor,
        mask_class=opt.mask_type,
        resize=opt.img_size,
        start_channel=opt.start_channel,
        channel=opt.input_channel,
        train_ratio=opt.train_ratio,
    )
    loader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=getattr(opt, "num_workers", 4),
        pin_memory=True,
    )
    return loader, opt.input_channel
