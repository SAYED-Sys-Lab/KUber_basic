
import os

VAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_store')


def init_storage():
    os.makedirs(VAULT_DIR, exist_ok=True)


def _model_path(knowledge_id: str) -> str:
    return os.path.join(VAULT_DIR, f'{knowledge_id}.pt')


def save_model(knowledge_id: str, model_bytes: bytes) -> str:
    path = _model_path(knowledge_id)
    with open(path, 'wb') as f:
        f.write(model_bytes)
    return path


def load_model(knowledge_id: str) -> bytes:
    with open(_model_path(knowledge_id), 'rb') as f:
        return f.read()


def model_exists(knowledge_id: str) -> bool:
    return os.path.isfile(_model_path(knowledge_id))


def list_models():
    if not os.path.isdir(VAULT_DIR):
        return []
    return [
        fname[:-3]
        for fname in os.listdir(VAULT_DIR)
        if fname.endswith('.pt')
    ]