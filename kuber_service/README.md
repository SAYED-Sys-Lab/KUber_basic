# kuber_service — Metadatabase Service

`kuber_service` is a lightweight Flask REST API that maintains a SQLite
metadatabase with two registries:

1. **Entities registry** — tracks which learning entities are active and what
   kind of ML job they are running.
2. **Knowledge registry** — indexes every piece of ML knowledge (trained model)
   that entities have uploaded to `kuber_vault`, including its accuracy and
   vault path, so other entities can discover and retrieve it.

Runs on **`http://localhost:5001`** by default.

---

## File overview

| File          | Responsibility                                         |
|---------------|--------------------------------------------------------|
| `database.py` | SQLite schema, connection helper, and query functions  |
| `app.py`      | Flask route definitions and service entry point        |

---

## Database schema

### `entities` table

| Column          | Type      | Description                              |
|-----------------|-----------|------------------------------------------|
| `entity_id`     | TEXT (PK) | Unique entity identifier (e.g. `entity_0`) |
| `job_type`      | TEXT      | ML task description                      |
| `device`        | TEXT      | `cpu` or `cuda`                          |
| `status`        | TEXT      | `active` (default)                       |
| `registered_at` | TIMESTAMP | Auto-set on insert/update                |

### `knowledge` table

| Column          | Type      | Description                                      |
|-----------------|-----------|--------------------------------------------------|
| `knowledge_id`  | TEXT (PK) | UUID assigned at upload time                     |
| `entity_id`     | TEXT (FK) | Entity that produced this knowledge              |
| `accuracy`      | REAL      | Test accuracy (%) of the stored model            |
| `model_type`    | TEXT      | Model architecture name                          |
| `dataset_info`  | TEXT      | Dataset/partition description                    |
| `vault_path`    | TEXT      | Absolute path to the `.pt` file in kuber_vault   |
| `round_number`  | INTEGER   | Training round when this knowledge was produced  |
| `registered_at` | TIMESTAMP | Auto-set on insert                               |

---

## API endpoints

### `POST /entities/register`

Register or refresh a learning entity. If the `entity_id` already exists it
is updated (upsert).

**Request body (JSON)**
```json
{
  "entity_id": "entity_0",
  "job_type":  "image_classification_cifar10",
  "device":    "cpu"
}
```

**Response**
```json
{ "status": "registered", "entity_id": "entity_0" }
```

---

### `GET /entities`

List all entities with `status = 'active'`.

**Response**
```json
[
  {
    "entity_id": "entity_0",
    "job_type":  "image_classification_cifar10",
    "device":    "cpu",
    "status":    "active",
    "registered_at": "2025-01-01 12:00:00"
  },
  ...
]
```

---

### `POST /knowledge/register`

Register metadata for a model that has been uploaded to `kuber_vault`.

**Request body (JSON)**
```json
{
  "knowledge_id": "550e8400-e29b-41d4-a716-446655440000",
  "entity_id":    "entity_0",
  "accuracy":     72.5,
  "model_type":   "SimpleCNN",
  "dataset_info": "CIFAR10_entity0_nonIID_alpha0.5",
  "vault_path":   "/path/to/model_store/550e8400….pt",
  "round_number": 5
}
```

`knowledge_id` is optional — a UUID is generated automatically if omitted.

**Response**
```json
{ "status": "registered", "knowledge_id": "550e8400-…" }
```

---

### `GET /knowledge/query`

Find knowledge entries from *other* entities whose accuracy exceeds a given
threshold. Used by entities in the **Case 2 (degraded)** branch.

**Query parameters**

| Parameter          | Type  | Description                              |
|--------------------|-------|------------------------------------------|
| `entity_id`        | str   | The requesting entity (excluded from results) |
| `current_accuracy` | float | Only return entries with higher accuracy |
| `top_k`            | int   | Maximum number of entries to return (default 3) |

**Example request**
```
GET /knowledge/query?entity_id=entity_0&current_accuracy=65.3&top_k=1
```

**Response**
```json
{
  "knowledge_list": [
    {
      "knowledge_id":  "550e8400-…",
      "entity_id":     "entity_2",
      "accuracy":      74.1,
      "model_type":    "SimpleCNN",
      "dataset_info":  "CIFAR10_entity2_nonIID_alpha0.5",
      "vault_path":    "/path/to/model_store/550e8400….pt",
      "round_number":  8,
      "registered_at": "2025-01-01 12:05:00"
    }
  ]
}
```

---

### `GET /knowledge`

List all registered knowledge entries ordered by accuracy (descending).

---

### `GET /health`

```json
{ "status": "ok", "service": "kuber_service" }
```

---

## Running the service

```bash
cd kuber_service
python app.py
```

The SQLite database file (`metadatabase.db`) is created automatically in the
`kuber_service/` directory on first run.

To reset the metadatabase, simply delete `metadatabase.db` and restart.