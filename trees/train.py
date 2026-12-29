"""Training with fastai, on a CPU or a GPU.

The first four recipes come from the coursework: frozen body, fine-tuning, growing the
picture little by little, and mixing pairs of photos. The fifth adds photos. `trees
export` picks one looking only at the validation photos.
"""

import json
from collections import Counter
from pathlib import Path

import torch
from fastai.callback.all import *  # noqa: F403 - adds fine_tune and lr_find to Learner
from fastai.callback.mixup import MixUp
from fastai.data.all import CategoryBlock, DataBlock, GrandparentSplitter, parent_label
from fastai.learner import Callback, Learner
from fastai.metrics import accuracy
from fastai.optimizer import Adam
from fastai.torch_core import set_seed
from fastai.vision.augment import RandomResizedCrop, aug_transforms
from fastai.vision.data import ImageBlock

from trees import data
from trees.model import TreeNet, groups
from trees.species import KEYS

RECIPES: dict[str, dict] = {
    "frozen": {"steps": [(224, 4)], "frozen": True},
    "fine-tuned": {"steps": [(224, 8)]},
    "growing": {"steps": [(160, 5), (224, 4), (288, 3)]},
    "growing + mixup": {"steps": [(160, 5), (224, 4), (288, 3)], "mixup": 0.4},
    "growing, twice the photos": {"steps": [(160, 5), (224, 4), (288, 3)], "photos": 600},
}


class HalfPrecision(Callback):
    """bfloat16 inside the network: several times faster on recent CPUs."""

    def before_batch(self) -> None:
        device = self.xb[0].device.type
        self.context = torch.autocast(device, torch.bfloat16)
        self.context.__enter__()

    def after_pred(self) -> None:
        self.context.__exit__(None, None, None)
        self.learn.pred = self.pred.float()


def listed(folder: Path, each: int) -> list[Path]:
    """The validation photos and the first `each` training photos of every species."""
    taken: Counter[str] = Counter()
    files = []
    for row in data.read():
        if row["split"] == "train":
            taken[row["species"]] += 1
            if taken[row["species"]] > each:
                continue
        if row["split"] != "test":
            files.append(data.path_of(row, folder))
    return files


def loaders(photos: Path, size: int, each: int = 300, batch: int = 32, workers: int = 4):
    return DataBlock(
        blocks=(ImageBlock, CategoryBlock(vocab=list(KEYS))),
        get_items=lambda folder: listed(folder, each),
        splitter=GrandparentSplitter(train_name="train", valid_name="valid"),
        get_y=parent_label,
        item_tfms=RandomResizedCrop(size, min_scale=0.35),
        batch_tfms=aug_transforms(max_rotate=15, max_lighting=0.3, max_warp=0.1, size=size),
    ).dataloaders(photos, bs=batch, num_workers=workers)


def train(name: str, photos: Path, weights: Path, target: Path, seed: int = 1) -> float:
    """Train one recipe, save it and return its accuracy on the validation photos."""
    recipe = RECIPES[name]
    set_seed(seed)
    net = TreeNet(weights).to(memory_format=torch.channels_last)
    learner = None
    for size, epochs in recipe["steps"]:
        batches = loaders(photos, size, recipe.get("photos", 300))
        if learner is None:
            learner = Learner(
                batches,
                net,
                splitter=groups,
                metrics=accuracy,
                opt_func=Adam,
                cbs=[HalfPrecision()],
            )
        learner.dls = batches
        extra = [MixUp(recipe["mixup"])] if "mixup" in recipe else []
        learner.freeze()
        if recipe.get("frozen"):
            learner.fit_one_cycle(epochs, 3e-3, cbs=extra)
        else:
            learner.fine_tune(epochs, base_lr=2e-3, freeze_epochs=1, cbs=extra)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), target)
    score = float(learner.validate()[1])
    target.with_suffix(".json").write_text(
        json.dumps({"recipe": name, "size": size, "seed": seed, "valid": round(score, 4)}) + "\n"
    )
    return score
