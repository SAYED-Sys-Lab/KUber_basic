import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'metadatabase.db')


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS entities (
            entity_id   TEXT PRIMARY KEY,
            job_type    TEXT NOT NULL,
            device      TEXT,
            status      TEXT DEFAULT 'active',
            registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS knowledge (
            knowledge_id  TEXT PRIMARY KEY,
            entity_id     TEXT NOT NULL,
            accuracy      REAL NOT NULL,
            model_type    TEXT,
            dataset_info  TEXT,
            vault_path    TEXT NOT NULL,
            round_number  INTEGER,
            registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (entity_id) REFERENCES entities(entity_id)
        )
    ''')

    conn.commit()
    conn.close()


def upsert_entity(entity_id: str, job_type: str, device: str):
    conn = get_connection()
    conn.execute(
        '''INSERT INTO entities (entity_id, job_type, device, status)
           VALUES (?, ?, ?, 'active')
           ON CONFLICT(entity_id) DO UPDATE SET
               job_type=excluded.job_type,
               device=excluded.device,
               status='active',
               registered_at=CURRENT_TIMESTAMP''',
        (entity_id, job_type, device),
    )
    conn.commit()
    conn.close()


def fetch_active_entities():
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM entities WHERE status='active'"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def insert_knowledge(knowledge_id: str, entity_id: str, accuracy: float,
                     model_type: str, dataset_info: str,
                     vault_path: str, round_number: int):
    conn = get_connection()
    conn.execute(
        '''INSERT INTO knowledge
               (knowledge_id, entity_id, accuracy, model_type,
                dataset_info, vault_path, round_number)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (knowledge_id, entity_id, accuracy, model_type,
         dataset_info, vault_path, round_number),
    )
    conn.commit()
    conn.close()


def query_better_knowledge(entity_id: str, current_accuracy: float, top_k: int = 3):
    conn = get_connection()
    rows = conn.execute(
        '''SELECT * FROM knowledge
           WHERE entity_id != ? AND accuracy > ?
           ORDER BY accuracy DESC
           LIMIT ?''',
        (entity_id, current_accuracy, top_k),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def fetch_all_knowledge():
    conn = get_connection()
    rows = conn.execute(
        'SELECT * FROM knowledge ORDER BY accuracy DESC'
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]