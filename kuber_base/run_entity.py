
import sys
from entity import LearningEntity
from config import NUM_ROUNDS

if __name__ == '__main__':
    entity_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if entity_id not in range(4):
        print('entity_id must be 0, 1, 2, or 3')
        sys.exit(1)

    print(f'Starting entity {entity_id}…')
    entity = LearningEntity(entity_id=entity_id)
    entity.run(num_rounds=NUM_ROUNDS)