
import uuid
from flask import Flask, request, jsonify

from database import (
    init_db,
    upsert_entity,
    fetch_active_entities,
    insert_knowledge,
    query_better_knowledge,
    fetch_all_knowledge,
)

app = Flask(__name__)


@app.route('/entities/register', methods=['POST'])
def register_entity():
    data = request.get_json(force=True)
    entity_id = data.get('entity_id')
    job_type  = data.get('job_type')
    device    = data.get('device', 'cpu')

    if not entity_id or not job_type:
        return jsonify({'error': 'entity_id and job_type are required'}), 400

    upsert_entity(entity_id, job_type, device)
    return jsonify({'status': 'registered', 'entity_id': entity_id})


@app.route('/entities', methods=['GET'])
def list_entities():
    return jsonify(fetch_active_entities())


@app.route('/knowledge/register', methods=['POST'])
def register_knowledge():
    data = request.get_json(force=True)

    knowledge_id = data.get('knowledge_id') or str(uuid.uuid4())
    entity_id    = data.get('entity_id')
    accuracy     = data.get('accuracy')
    vault_path   = data.get('vault_path')

    if not entity_id or accuracy is None or not vault_path:
        return jsonify({'error': 'entity_id, accuracy, and vault_path are required'}), 400

    insert_knowledge(
        knowledge_id=knowledge_id,
        entity_id=entity_id,
        accuracy=float(accuracy),
        model_type=data.get('model_type', 'Unknown'),
        dataset_info=data.get('dataset_info', ''),
        vault_path=vault_path,
        round_number=int(data.get('round_number', 0)),
    )
    return jsonify({'status': 'registered', 'knowledge_id': knowledge_id})


@app.route('/knowledge/query', methods=['GET'])
def query_knowledge():
    entity_id        = request.args.get('entity_id')
    current_accuracy = float(request.args.get('current_accuracy', 0.0))
    top_k            = int(request.args.get('top_k', 3))

    if not entity_id:
        return jsonify({'error': 'entity_id is required'}), 400

    knowledge_list = query_better_knowledge(entity_id, current_accuracy, top_k)
    return jsonify({'knowledge_list': knowledge_list})


@app.route('/knowledge', methods=['GET'])
def list_knowledge():
    return jsonify(fetch_all_knowledge())


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'kuber_service'})


if __name__ == '__main__':
    print('Initialising metadatabase…')
    init_db()
    print('Starting kuber_service on http://0.0.0.0:5001')
    app.run(host='0.0.0.0', port=5001, debug=False)