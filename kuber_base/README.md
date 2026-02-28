# kuber_base — Learning Entities

`kuber_base` contains the four independent learning entities that form the
client-side of the Kuber framework. Each entity trains a convolutional neural
network on a private, non-i.i.d. slice of CIFAR-10 and participates in
knowledge sharing via `kuber_service` and `kuber_vault`.

---

## File overview

| File                   | Responsibility                                                   |
|------------------------|------------------------------------------------------------------|
| `config.py`            | All hyperparameters, service URLs, dataset paths                 |
| `dataset.py`           | Dirichlet non-i.i.d. CIFAR-10 partitioning + common test set     |
| `model.py`             | `SimpleCNN` — three-block CNN for CIFAR-10                       |
| `trainer.py`           | `train_one_round()` and `evaluate()` helpers                     |
| `knowledge_distill.py` | Logit-based knowledge distillation loss and fine-tuning loop     |
| `entity.py`            | `LearningEntity` class — full round-by-round learning loop       |
| `run_entity.py`        | CLI entry point for a single entity                              |
| `run_all.py`           | Launches all four entities concurrently via threads              |

---

## Dataset partitioning

CIFAR-10 training images are divided among the four entities using a
**Dirichlet(α) distribution** applied independently per class.

- `α = 0.5` (default) produces strongly heterogeneous distributions:
  some entities see many samples from class *i* and almost none from class *j*.
- Smaller α → more heterogeneous; `α → ∞` → i.i.d. uniform split.
- `numpy.random.seed(42)` is set before partitioning so the split is
  identical across all runs and all entities.

```
Entity 0:  ████████░░░░░░░░  class 0 heavy
Entity 1:  ░░░░████████░░░░  class 4 heavy
Entity 2:  ░░░░░░░░████████  class 7 heavy
Entity 3:  ████░░░░░░░░████  mixed
```

A **common test set** of 2 000 samples (fixed by `seed=0`) is drawn from the
official CIFAR-10 test split and shared identically by all entities, enabling
fair cross-entity performance comparison.

---

## Model — SimpleCNN

```
Input  (3 × 32 × 32)
  Conv2d(3→32,  k=3) → BN → ReLU → MaxPool(2)   →  32 × 16 × 16
  Conv2d(32→64, k=3) → BN → ReLU → MaxPool(2)   →  64 ×  8 ×  8
  Conv2d(64→128,k=3) → BN → ReLU → MaxPool(2)   → 128 ×  4 ×  4
  Flatten  →  2048
  FC(2048→256) → ReLU → Dropout(0.5)
  FC(256→10)
Output (10 logits)
```

---

## Learning loop

```
entity.register_at_service()          # POST /entities/register → kuber_service

for round in 1 … NUM_ROUNDS:
    train_one_round()                  # SGD for LOCAL_EPOCHS on private data
    curr_acc = evaluate(common_test)

    if curr_acc > best_acc:            # ── Case 1: SHARE ──────────────────────
        upload model  → kuber_vault    # POST /models/upload
        register meta → kuber_service  # POST /knowledge/register
        best_acc = curr_acc

    else:                              # ── Case 2: RETRIEVE ───────────────────
        query meta  ← kuber_service    # GET  /knowledge/query?entity_id=…
        get index (knowledge_id)
        download teacher ← kuber_vault # GET  /models/download/<knowledge_id>
        apply_knowledge_distillation(student=self.model, teacher=teacher)
        re-evaluate
```

---

## Knowledge distillation

When performance degrades, the entity retrieves the best available teacher
model (highest accuracy among other entities' uploads) and runs
**logit-based KD** (Hinton et al., 2015):

```
L = α · CE(student_logits, y)
  + (1−α) · T² · KL( softmax(student/T) ‖ softmax(teacher/T) )
```

| Symbol | Parameter        | Default |
|--------|------------------|---------|
| α      | `KD_ALPHA`       | `0.5`   |
| T      | `KD_TEMPERATURE` | `4.0`   |
| epochs | `KD_EPOCHS`      | `3`     |

The T² scaling factor compensates for the reduced gradient magnitudes
caused by soft-target smoothing.

---

## Usage

> Run all commands from inside the `kuber_base/` directory.
> `kuber_service` (port 5001) and `kuber_vault` (port 5002) must be running.

**Run all four entities concurrently:**
```bash
python run_all.py
```

**Run a single entity:**
```bash
python run_entity.py <entity_id>   # entity_id ∈ {0, 1, 2, 3}
python run_entity.py 2
```

---

## Configuration reference (`config.py`)

| Parameter          | Default   | Description                                       |
|--------------------|-----------|---------------------------------------------------|
| `SERVICE_URL`      | `…:5001`  | kuber_service base URL                            |
| `VAULT_URL`        | `…:5002`  | kuber_vault base URL                              |
| `DIRICHLET_ALPHA`  | `0.5`     | Non-i.i.d. heterogeneity (lower → more skewed)   |
| `COMMON_TEST_SIZE` | `2000`    | Shared test-set size                              |
| `BATCH_SIZE`       | `64`      | Mini-batch size                                   |
| `LOCAL_EPOCHS`     | `5`       | SGD epochs per round                              |
| `LEARNING_RATE`    | `0.01`    | SGD base learning rate                            |
| `NUM_ROUNDS`       | `20`      | Rounds per entity                                 |
| `KD_TEMPERATURE`   | `4.0`     | Distillation temperature T                        |
| `KD_ALPHA`         | `0.5`     | CE loss weight in distillation                    |
| `KD_EPOCHS`        | `3`       | Fine-tuning epochs during KD                      |