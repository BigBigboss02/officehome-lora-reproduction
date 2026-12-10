"""OfficeHome image splits and reproducible source-domain minibatches."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from torchvision.datasets import ImageFolder


DOMAIN_NAMES = ("Art", "Clipart", "Product", "Real_World")
DOMAIN_ALIASES = (("Art", "A"), ("Clipart", "C"), ("Product", "P"),
                  ("Real_World", "Real World", "RealWorld", "R"))
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# Seed derivation adapted from DomainBed. Copyright (c) Facebook, Inc. and its affiliates.
def seed_hash(*values):
    """Keep the same split and minibatch seeds as the archived runs."""
    return int(hashlib.md5(str(values).encode("utf-8")).hexdigest(), 16) % (2**31)


def resolve_domain_directories(data_dir):
    """Accept an extracted OfficeHome directory or its containing directory."""
    root = Path(data_dir).expanduser().resolve()
    candidates = [root / name for name in ("office_home", "OfficeHome", "OfficeHomeDataset_10072016")]
    for candidate in [*candidates, root]:
        matches = [
            list(dict.fromkeys((candidate / alias).resolve() for alias in aliases
                               if (candidate / alias).is_dir()))
            for aliases in DOMAIN_ALIASES
        ]
        if not all(matches):
            continue
        for name, paths in zip(DOMAIN_NAMES, matches):
            if len(paths) != 1:
                raise ValueError(f"Ambiguous OfficeHome domain {name!r} at {candidate}: {paths}")
        return candidate, [paths[0] for paths in matches]
    raise FileNotFoundError(f"Cannot find OfficeHome at {root}. Expected domain folders "
                            "Art, Clipart, Product, and Real_World or Real World.")


@contextmanager
def augmentation_seed(seed):
    """Isolate image augmentation from routing noise and other model randomness."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        # Seed only the CPU generator: torch.manual_seed also changes CUDA RNGs.
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


class ImageSplit(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            position, seed = index
            with augmentation_seed(seed):
                image, label = self.dataset[self.indices[position]]
                return self.transform(image), label
        image, label = self.dataset[self.indices[index]]
        return self.transform(image), label


class StepBatchSampler(Sampler):
    """Sample with replacement using a separate generator for each update."""

    def __init__(self, length, batch_size, seed, domain, start_step, steps):
        self.length, self.batch_size = length, batch_size
        self.seed, self.domain = seed, domain
        self.start_step, self.steps = start_step, steps

    def __iter__(self):
        for step in range(self.start_step, self.steps):
            generator = torch.Generator().manual_seed(seed_hash(self.seed, self.domain, step))
            positions = torch.randint(self.length, (self.batch_size,), generator=generator).tolist()
            seeds = torch.randint(2**31, (self.batch_size,), generator=generator).tolist()
            yield list(zip(positions, seeds))

    def __len__(self):
        return max(0, self.steps - self.start_step)


# Dataset conventions adapted from DomainBed. Copyright (c) Facebook, Inc. and its affiliates.
class OfficeHomeData:
    """Train on 80% of each source domain, selecting checkpoints on the remaining 20%.

    The paper scores the selected checkpoints on the held-out domain's 80% partition.
    """

    domain_names = DOMAIN_NAMES

    def __init__(self, data_dir, target, trial_seed=0, holdout_fraction=0.2):
        if target not in range(len(self.domain_names)):
            raise ValueError(f"target must be an OfficeHome domain index between 0 and {len(self.domain_names) - 1}")
        if not 0 < holdout_fraction < 1:
            raise ValueError("holdout_fraction must be between zero and one")
        root, directories = resolve_domain_directories(data_dir)
        datasets = [ImageFolder(directory, allow_empty=True) for directory in directories]
        self.root, self.target = root, target
        self.trial_seed, self.holdout_fraction = trial_seed, holdout_fraction
        self.source_domains = [index for index in range(len(self.domain_names)) if index != target]
        self.train, self.val = {}, {}
        self.class_names = sorted({name for dataset in datasets for name in dataset.classes})
        class_to_idx = {name: index for index, name in enumerate(self.class_names)}
        self._metadata = {}
        training_transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.3),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ])
        evaluation_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ])
        for domain, (name, directory, domain_dataset) in enumerate(zip(self.domain_names, directories, datasets)):
            old_classes = domain_dataset.classes
            domain_dataset.samples = [(path, class_to_idx[old_classes[label]])
                                      for path, label in domain_dataset.samples]
            domain_dataset.imgs = domain_dataset.samples
            domain_dataset.targets = [label for _, label in domain_dataset.samples]
            domain_dataset.classes = self.class_names.copy()
            domain_dataset.class_to_idx = class_to_idx.copy()
            indices = list(range(len(domain_dataset)))
            split_seed = seed_hash(trial_seed, domain)
            np.random.RandomState(split_seed).shuffle(indices)
            count = int(len(indices) * holdout_fraction)
            outside, inside = indices[:count], indices[count:]
            if not outside or not inside:
                raise ValueError(f"OfficeHome domain {name} needs nonempty training/test and holdout partitions")
            self._metadata[name] = {
                "domain_index": domain, "split_seed": split_seed,
                "in_indices": inside, "out_indices": outside,
                # Hash names and labels to detect dataset changes during resume.
                "samples_sha256": hashlib.sha256("\n".join(
                    f"{Path(path).relative_to(directory).as_posix()}:{label}"
                    for path, label in domain_dataset.samples
                ).encode("utf-8")).hexdigest(),
            }
            if domain == target:
                self.test = ImageSplit(domain_dataset, inside, evaluation_transform)
            else:
                self.train[domain] = ImageSplit(domain_dataset, inside, training_transform)
                self.val[domain] = ImageSplit(domain_dataset, outside, evaluation_transform)

    def split_metadata(self):
        return {
            "domain_names": list(self.domain_names), "class_names": self.class_names,
            "target": self.target, "source_domains": self.source_domains,
            "trial_seed": self.trial_seed, "holdout_fraction": self.holdout_fraction,
            "domains": self._metadata,
            "test_partition": "held-out domain in partition (80% at default holdout)",
            "dataset": "OfficeHome",
        }

    def training_batches(self, batch_size, seed, start_step=0, steps=5001, num_workers=0):
        if batch_size < 1 or num_workers < 0 or not 0 <= start_step <= steps:
            raise ValueError("Invalid batch size, worker count, or update range")
        loaders = []
        for domain in self.source_domains:
            # An explicit loader generator prevents DataLoader's worker base seed
            # from consuming the global model RNG even when num_workers is zero.
            generator = torch.Generator().manual_seed(seed_hash(seed, domain, "loader"))
            loaders.append(DataLoader(
                self.train[domain],
                batch_sampler=StepBatchSampler(len(self.train[domain]), batch_size, seed,
                                              domain, start_step, steps),
                num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                persistent_workers=num_workers > 0, generator=generator,
            ))
        yield from zip(*loaders)
