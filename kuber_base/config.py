
import os

SERVICE_URL = 'http://localhost:5001'
VAULT_URL   = 'http://localhost:5002'

DATASET         = 'CIFAR10'
NUM_CLASSES     = 10
NUM_ENTITIES    = 4

DATA_DIR        = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

DIRICHLET_ALPHA = 0.5

COMMON_TEST_SIZE = 2000

BATCH_SIZE    = 64
LOCAL_EPOCHS  = 5
LEARNING_RATE = 0.01
NUM_ROUNDS    = 20

MODEL_TYPE = 'SimpleCNN'

KD_TEMPERATURE = 4.0
KD_ALPHA       = 0.5
KD_EPOCHS      = 3
