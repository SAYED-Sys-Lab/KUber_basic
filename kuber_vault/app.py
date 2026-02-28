
import io
from flask import Flask, request, jsonify, send_file

from storage import init_storage, save_model, load_model, model_exists, list_models

app = Flask(__name__)


@app.route('/models/upload', methods=['POST'])
def upload_model():
    knowledge_id = request.form.get('knowledge_id')
    if not knowledge_id:
        return jsonify({'error': 'knowledge_id is required'}), 400

    if 'model_file' not in request.files:
        return jsonify({'error': 'model_file is required'}), 400

    model_bytes = request.files['model_file'].read()
    vault_path  = save_model(knowledge_id, model_bytes)

    return jsonify({
        'status':       'uploaded',
        'knowledge_id': knowledge_id,
        'vault_path':   vault_path,
        'size_bytes':   len(model_bytes),
    })


@app.route('/models/download/<knowledge_id>', methods=['GET'])
def download_model(knowledge_id):
    if not model_exists(knowledge_id):
        return jsonify({'error': f'Model {knowledge_id!r} not found'}), 404

    model_bytes = load_model(knowledge_id)
    return send_file(
        io.BytesIO(model_bytes),
        mimetype='application/octet-stream',
        as_attachment=True,
        download_name=f'{knowledge_id}.pt',
    )


@app.route('/models/list', methods=['GET'])
def list_all_models():
    models = list_models()
    return jsonify({'models': models, 'count': len(models)})


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'kuber_vault'})


if __name__ == '__main__':
    print('Initialising model store…')
    init_storage()
    print('Starting kuber_vault on http://0.0.0.0:5002')
    app.run(host='0.0.0.0', port=5002, debug=False)