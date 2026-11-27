"""Apply cached training-only statistics in memory without modifying source metadata."""
import json
from pathlib import Path


def apply_training_stats(train_dataset, eval_dataset, cache_path, dataset_root, eval_split):
    import numpy as np

    payload=json.loads(Path(cache_path).read_text(encoding='utf-8-sig'))
    if Path(payload['source_root']).resolve() != Path(dataset_root).resolve():
        raise ValueError('Training-statistics cache belongs to another dataset')
    if payload['eval_split'] != eval_split:
        raise ValueError('Training-statistics cache uses another episode split')
    selected=train_dataset.episodes
    if selected is None:
        selected=list(range(train_dataset.num_episodes))
    if set(selected) != set(payload['normalization_train_episodes']):
        raise ValueError('Training episode selection differs from the statistics cache')
    for dataset in (train_dataset, eval_dataset):
        if dataset is not None:
            for key, stats in payload['stats'].items():
                dataset.meta.stats[key]={name:np.asarray(value) for name,value in stats.items()}
    return train_dataset, eval_dataset
