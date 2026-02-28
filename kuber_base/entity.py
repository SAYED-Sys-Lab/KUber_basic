
import io
import logging
import time
import uuid

import requests
import torch

from config import SERVICE_URL, VAULT_URL, MODEL_TYPE, NUM_ROUNDS
from dataset import get_dataloaders
from knowledge_distill import apply_knowledge_distillation
from model import get_model
from trainer import evaluate, train_one_round

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(name)-14s  %(levelname)s  %(message)s',
)


class LearningEntity:
    def __init__(self, entity_id: int, device: str | None = None):
        self.entity_id  = f'entity_{entity_id}'
        self.entity_idx = entity_id
        self.device     = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model      = get_model().to(self.device)
        self.log        = logging.getLogger(self.entity_id)
        self.best_acc   = 0.0
        self.round      = 0

        self.train_loader, self.test_loader = get_dataloaders(entity_id)
        self.log.info(
            f'Initialised on {self.device}  |  '
            f'train={len(self.train_loader.dataset)}  '
            f'test={len(self.test_loader.dataset)}'
        )


    def register_at_service(self):
        payload = {
            'entity_id': self.entity_id,
            'job_type':  f'image_classification_cifar10',
            'device':    self.device,
        }
        resp = requests.post(f'{SERVICE_URL}/entities/register', json=payload, timeout=10)
        resp.raise_for_status()
        self.log.info('Registered at kuber_service.')

    def _serialize_model(self) -> bytes:
        buf = io.BytesIO()
        torch.save(self.model.state_dict(), buf)
        buf.seek(0)
        return buf.read()

    def upload_knowledge(self, accuracy: float):
        knowledge_id = str(uuid.uuid4())
        model_bytes  = self._serialize_model()

        resp = requests.post(
            f'{VAULT_URL}/models/upload',
            files={'model_file': (f'{knowledge_id}.pt', model_bytes,
                                  'application/octet-stream')},
            data={'knowledge_id': knowledge_id},
            timeout=30,
        )
        resp.raise_for_status()
        vault_path = resp.json()['vault_path']
        self.log.info(f'[UPLOAD] knowledge_id={knowledge_id}  '
                      f'acc={accuracy:.2f}%  vault_path={vault_path}')

        meta = {
            'knowledge_id': knowledge_id,
            'entity_id':    self.entity_id,
            'accuracy':     accuracy,
            'model_type':   MODEL_TYPE,
            'dataset_info': f'CIFAR10_entity{self.entity_idx}_nonIID_alpha{0.5}',
            'vault_path':   vault_path,
            'round_number': self.round,
        }
        resp = requests.post(f'{SERVICE_URL}/knowledge/register', json=meta, timeout=10)
        resp.raise_for_status()
        self.log.info(f'[REGISTER] Knowledge metadata registered at kuber_service.')

    def retrieve_and_distill(self, current_acc: float):
        resp = requests.get(
            f'{SERVICE_URL}/knowledge/query',
            params={
                'entity_id':        self.entity_id,
                'current_accuracy': current_acc,
                'top_k':            1,
            },
            timeout=10,
        )
        resp.raise_for_status()
        knowledge_list = resp.json().get('knowledge_list', [])

        if not knowledge_list:
            self.log.info('[RETRIEVE] No better knowledge available yet — skipping KD.')
            return

        best      = knowledge_list[0]
        kid       = best['knowledge_id']
        teach_acc = best['accuracy']
        self.log.info(f'[RETRIEVE] Found knowledge_id={kid}  teacher_acc={teach_acc:.2f}%')

        resp = requests.get(f'{VAULT_URL}/models/download/{kid}', timeout=30)
        resp.raise_for_status()

        teacher = get_model().to(self.device)
        state_dict = torch.load(
            io.BytesIO(resp.content),
            map_location=self.device,
            weights_only=True,
        )
        teacher.load_state_dict(state_dict)
        teacher.eval()
        self.log.info('[RETRIEVE] Teacher model loaded from kuber_vault.')

        self.log.info('[KD] Starting logit-based knowledge distillation…')
        self.model = apply_knowledge_distillation(
            self.model, teacher, self.train_loader, self.device
        )
        self.log.info('[KD] Distillation complete.')


    def run(self, num_rounds: int = NUM_ROUNDS):
        self.register_at_service()

        self.best_acc = evaluate(self.model, self.test_loader, self.device)
        self.log.info(f'Initial test accuracy: {self.best_acc:.2f}%')

        for r in range(1, num_rounds + 1):
            self.round = r
            self.log.info(f'── Round {r}/{num_rounds} ──────────────────────────')

            loss, tr_acc = train_one_round(self.model, self.train_loader, self.device)
            self.log.info(f'Train  loss={loss:.4f}  acc={tr_acc:.2f}%')

            curr_acc = evaluate(self.model, self.test_loader, self.device)
            self.log.info(
                f'Test   acc={curr_acc:.2f}%  '
                f'(best={self.best_acc:.2f}%  '
                f'Δ={curr_acc - self.best_acc:+.2f}%)'
            )

            if curr_acc > self.best_acc:
                self.log.info('→ Performance improved. Uploading knowledge…')
                self.upload_knowledge(curr_acc)
                self.best_acc = curr_acc
            else:
                self.log.info('→ Performance degraded. Retrieving external knowledge…')
                self.retrieve_and_distill(curr_acc)

                post_acc = evaluate(self.model, self.test_loader, self.device)
                self.log.info(f'Post-KD test acc={post_acc:.2f}%')
                if post_acc > self.best_acc:
                    self.best_acc = post_acc

            time.sleep(0.05)

        self.log.info(f'Training finished. Best accuracy: {self.best_acc:.2f}%')