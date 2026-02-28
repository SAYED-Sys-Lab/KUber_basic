
import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from config import (
    NUM_ENTITIES, DIRICHLET_ALPHA, BATCH_SIZE,
    COMMON_TEST_SIZE, DATA_DIR,
)


def _train_transform():
    return T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465),
                    (0.2023, 0.1994, 0.2010)),
    ])


def _test_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465),
                    (0.2023, 0.1994, 0.2010)),
    ])


def _dirichlet_partition(labels: np.ndarray, num_entities: int, alpha: float):
    num_classes   = int(labels.max()) + 1
    entity_indices = [[] for _ in range(num_entities)]

    for c in range(num_classes):
        class_idx = np.where(labels == c)[0]
        np.random.shuffle(class_idx)

        proportions = np.random.dirichlet(np.full(num_entities, alpha))
        counts = (proportions * len(class_idx)).astype(int)

        diff = len(class_idx) - counts.sum()
        counts[np.argmax(counts)] += diff

        start = 0
        for e in range(num_entities):
            end = start + counts[e]
            entity_indices[e].extend(class_idx[start:end].tolist())
            start = end

    return entity_indices


def get_dataloaders(entity_id: int):
    full_train = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True,  download=True, transform=_train_transform()
    )
    full_test = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=_test_transform()
    )

    np.random.seed(42)
    labels          = np.array(full_train.targets)
    entity_indices  = _dirichlet_partition(labels, NUM_ENTITIES, DIRICHLET_ALPHA)

    local_subset  = Subset(full_train, entity_indices[entity_id])
    local_loader  = DataLoader(
        local_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )

    np.random.seed(0)
    common_idx          = np.random.choice(len(full_test), COMMON_TEST_SIZE, replace=False)
    common_test_subset  = Subset(full_test, common_idx.tolist())
    common_test_loader  = DataLoader(
        common_test_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    return local_loader, common_test_loader


def describe_partition(entity_id: int):
    full_train = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=False,
        transform=_test_transform()
    )
    np.random.seed(42)
    labels         = np.array(full_train.targets)
    entity_indices = _dirichlet_partition(labels, NUM_ENTITIES, DIRICHLET_ALPHA)
    idx            = entity_indices[entity_id]
    entity_labels  = labels[idx]
    counts = {c: int((entity_labels == c).sum()) for c in range(10)}
    return {'total': len(idx), 'class_counts': counts}