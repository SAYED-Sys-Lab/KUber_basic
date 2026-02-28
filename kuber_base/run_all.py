
import threading
import time

import torchvision
import torchvision.transforms as T

from config import DATA_DIR, NUM_ENTITIES, NUM_ROUNDS
from entity import LearningEntity


def _pre_download_dataset():
    transform = T.ToTensor()
    torchvision.datasets.CIFAR10(root=DATA_DIR, train=True,  download=True, transform=transform)
    torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=transform)
    print('CIFAR-10 dataset ready.\n')


def _run_entity(entity_id: int, num_rounds: int):
    try:
        entity = LearningEntity(entity_id=entity_id)
        entity.run(num_rounds=num_rounds)
    except Exception as exc:
        print(f'[entity_{entity_id}] ERROR: {exc}')


if __name__ == '__main__':
    print('=== Kuber: starting all learning entities ===')
    print(f'  kuber_service → http://localhost:5001')
    print(f'  kuber_vault   → http://localhost:5002')
    print(f'  entities      → {NUM_ENTITIES}')
    print(f'  rounds        → {NUM_ROUNDS}\n')

    _pre_download_dataset()

    threads = [
        threading.Thread(
            target=_run_entity,
            args=(eid, NUM_ROUNDS),
            name=f'entity_{eid}',
            daemon=True,
        )
        for eid in range(NUM_ENTITIES)
    ]

    for eid, t in enumerate(threads):
        t.start()
        time.sleep(1.0)

    for t in threads:
        t.join()

    print('\n=== All learning entities have finished. ===')