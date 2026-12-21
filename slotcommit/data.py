"""SlotContrast WebDataset shards. Validation always uses complete videos."""

import io
import math
import random
from pathlib import Path

import numpy as np
import torch
import webdataset as wds
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset
from torchvision.transforms import RandomCrop


def _array(raw, field):
    return np.load(io.BytesIO(raw[field + ".npy"]), allow_pickle=False)


def _center(x):
    h, w = x.shape[-2:]
    size = min(h, w)
    i, j = round((h - size) / 2), round((w - size) / 2)
    return x[..., i : i + size, j : j + size]


def _ytvis_chunk(raw):
    frames = _array(raw, "video")
    count = len(frames) // 4
    if not count:
        return None
    start = 4 * int(np.random.permutation(count)[0])
    return {"video": frames[start : start + 4].copy(), "__key__": raw["__key__"]}


class Videos(IterableDataset):
    def __init__(self, root, recipe, train=False):
        self.recipe = recipe
        self.train = train
        name = "ytvis" if recipe.ytvis else recipe.dataset
        directory = Path(root) / ("ytvis2021_resized" if recipe.ytvis else name)
        split = "train" if train else "validation"
        count = (84 if train else 21) if recipe.ytvis else (305 if train else 8)
        self.urls = [str(directory / f"{name}-{split}-{i:06d}.tar") for i in range(count)]
        for path in self.urls:
            if not Path(path).is_file():
                raise FileNotFoundError(path)

    def __iter__(self):
        if self.recipe.ytvis and self.train:
            stream = wds.DataPipeline(
                wds.ResampledShards(self.urls, deterministic=True),
                wds.tarfile_to_samples(),
                wds.map(_ytvis_chunk),
                wds.shuffle(100),
            )
        else:
            stream = wds.WebDataset(
                self.urls,
                shardshuffle=100 if self.train else False,
                empty_check=False,
                nodesplitter=wds.split_by_node,
            )
            if self.train:
                stream = stream.shuffle(512)
        for raw in stream:
            yield self.prepare(raw)

    def prepare(self, raw):
        ytvis, size = self.recipe.ytvis, self.recipe.resolution
        frames = raw["video"] if self.train and ytvis else _array(raw, "video")
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
        if self.train and not ytvis:
            start = min(4 * random.randrange(math.ceil(len(video) / 4)), len(video) - 4)
            video = video[start : start + 4]
        video = video.float() / 255
        if ytvis:
            if self.train:
                h, w = video.shape[-2:]
                shape = (int(h / w * size), size) if w < h else (size, int(w / h * size))
                video = F.interpolate(video, size=shape, mode="bicubic").clamp_(0, 1)
                i, j, h, w = RandomCrop.get_params(video, (size, size))
                video = video[..., i : i + h, j : j + w]
            else:
                video = F.interpolate(_center(video), size=(size, size), mode="bicubic").clamp_(
                    0, 1
                )
        else:
            video = F.interpolate(video, size=(size, size), mode="bicubic", antialias=True)
            if self.train and random.random() <= 0.5:
                video = video.flip(-1)
        mean = video.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = video.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        sample = {"video": (video - mean) / std, "id": raw["__key__"]}
        if not self.train:
            gt = torch.from_numpy(_array(raw, "segmentations")).permute(0, 3, 1, 2)
            if ytvis:
                gt = _center(gt.ne(0).byte())
            gt = F.interpolate(gt, size=(size, size), mode="nearest-exact")
            sample["gt"] = gt if ytvis else gt[:, 0]
        return sample


def loader(root, recipe, *, train=False, batch_size=1, workers=0):
    if not train and batch_size != 1:
        raise ValueError("Full-video evaluation requires batch size 1")
    return DataLoader(
        Videos(root, recipe, train),
        batch_size=batch_size,
        num_workers=workers,
        drop_last=train,
        pin_memory=torch.cuda.is_available(),
    )
