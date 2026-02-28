# kuber_vault — Knowledge Vault

`kuber_vault` is a lightweight Flask REST API that acts as a binary object
store for ML model state-dicts. Each stored model is identified by a
`knowledge_id` (UUID) and persisted as a `.pt` file on the local filesystem.

Learning entities **upload** their improved models here (Case 1) and
**download** teacher models from here for knowledge distillation (Case 2).
The vault itself is index-free — all discovery and querying is handled by
`kuber_service`.

Runs on **`http://localhost:5002`** by default.

---

## File overview

| File         | Responsibility                                              |
|--------------|-------------------------------------------------------------|
| `storage.py` | Filesystem helpers: save, load, exists, list               |
| `app.py`     | Flask route definitions and service entry point             |

---

## Storage layout

Models are stored under `kuber_vault/model_store/`:

```
kuber_vault/
└── model_store/
    ├── 550e8400-e29b-41d4-a716-446655440000.pt
    ├── 6ba7b810-9dad-11d1-80b4-00c04fd430c8.pt
    └── ...
```

Each `.pt` file is a raw PyTorch state-dict saved with `torch.save()`.
The directory is created automatically on first run.

---

## API endpoints

### `POST /models/upload`

Upload a model file. The request must be `multipart/form-data`.

**Form fields**

| Field         | Type        | Description                             |
|---------------|-------------|-----------------------------------------|
| `knowledge_id`| string      | UUID that identifies this knowledge     |
| `model_file`  | file (.pt)  | Serialised PyTorch state-dict           |

**Example (curl)**
```bash
curl -X POST http://localhost:5002/models/upload \
     -F "knowledge_id=550e8400-e29b-41d4-a716-446655440000" \
     -F "model_file=@/path/to/model.pt"
```

**Response**
```json
{
  "status":       "uploaded",
  "knowledge_id": "550e8400-…",
  "vault_path":   "/abs/path/to/model_store/550e8400-….pt",
  "size_bytes":   1048576
}
```

The `vault_path` value is stored in `kuber_service`'s knowledge table so
entities can later identify where the file lives.

---

### `GET /models/download/<knowledge_id>`

Download a stored model by its `knowledge_id`.

**Example (curl)**
```bash
curl http://localhost:5002/models/download/550e8400-e29b-41d4-a716-446655440000 \
     -o teacher_model.pt
```

**Response** — binary `.pt` file stream (`application/octet-stream`).

Returns `404` with a JSON error body if the `knowledge_id` is not found.

---

### `GET /models/list`

List all stored knowledge IDs.

**Response**
```json
{
  "models": [
    "550e8400-e29b-41d4-a716-446655440000",
    "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
  ],
  "count": 2
}
```

---

### `GET /health`

```json
{ "status": "ok", "service": "kuber_vault" }
```

---

## Running the service

```bash
cd kuber_vault
python app.py
```

The `model_store/` directory is created automatically inside `kuber_vault/`
on first run.

To clear the vault, delete the contents of `model_store/` and remove the
corresponding rows from `kuber_service`'s `knowledge` table (or reset the
whole metadatabase).

---

## Design notes

- The vault is **content-agnostic**: it stores and serves raw bytes without
  inspecting the model architecture. Compatibility between stored models and
  the loading entity's architecture is the responsibility of `kuber_base`.
- Model files are never deduplicated or garbage-collected automatically.
  In a production system you would add retention policies and checksums.
- For security, only `weights_only=True` should be used when loading `.pt`
  files from untrusted sources (enforced in `kuber_base/entity.py`).