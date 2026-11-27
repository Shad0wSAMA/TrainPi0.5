"""Evaluate physical-unit action error and gripper trigger accuracy on held-out episodes."""
import argparse
from pathlib import Path

from scripts.training import configure_environment, write_json, NAMES, TASKS, task_dataset


def evaluate(checkpoint, samples=32, dataset_root=None):
    import os
    configure_environment()
    os.environ['HF_HUB_OFFLINE'] = '1'
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.scripts.lerobot_train import _preprocess_dataset_batch

    torch.set_num_threads(4)
    torch.manual_seed(1126)
    checkpoint = Path(checkpoint).resolve()
    cfg = TrainPipelineConfig.from_pretrained(checkpoint, cli_args=[])
    if dataset_root is not None:
        cfg.dataset.root = str(Path(dataset_root).resolve())
    else:
        recorded=Path(cfg.dataset.root)
        task=next((task for task in TASKS if recorded.name in (task,f'recording_dual_so101_{task}')),None)
        if task is not None and task_dataset(task).is_dir():
            cfg.dataset.root = str(task_dataset(task).resolve())
    cfg.policy.device = 'cuda'
    if cfg.policy.type == 'smolvla':
        cfg.policy.load_vlm_weights = False
    _, dataset = make_train_eval_datasets(cfg)
    if dataset is None:
        raise ValueError('Checkpoint has no held-out split; use a run trained with --eval-split .1')
    policy_class = SmolVLAPolicy if cfg.policy.type == 'smolvla' else ACTPolicy
    policy = policy_class.from_pretrained(checkpoint, config=cfg.policy).to('cuda').eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=checkpoint,
        preprocessor_overrides={'device_processor': {'device': 'cuda'}})
    indices = np.linspace(0, len(dataset)-1, min(samples,len(dataset)), dtype=int).tolist()
    predictions, targets = [], []
    for batch in DataLoader(Subset(dataset, indices), batch_size=1, num_workers=0):
        target = batch['action'][:, 0].numpy()
        processed = _preprocess_dataset_batch(batch, dataset.meta.camera_keys, cfg.rename_map, pre)
        policy.reset()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            action = policy.predict_action_chunk(processed)[:, 0]
            prediction = post(action).float().cpu().numpy()
        predictions.append(prediction)
        targets.append(target)
    predicted, target = np.concatenate(predictions), np.concatenate(targets)
    if not np.isfinite(predicted).all():
        raise ValueError('Nonfinite inference output')
    result = {'checkpoint': str(checkpoint), 'samples': len(indices), 'eval_episodes': dataset.episodes,
        'joint_mae': dict(zip(NAMES, np.abs(predicted-target).mean(0).tolist())),
        'gripper_trigger_accuracy': {side: float(((predicted[:,i]>=25)==(target[:,i]>=25)).mean())
                                     for side,i in [('left',5),('right',11)]},
        'note': 'First predicted action versus recorded trigger/absolute joints; offline metric, not robot success rate.'}
    write_json(checkpoint/'offline_evaluation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='.../checkpoints/000xxx/pretrained_model')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--dataset', type=Path, help='Read this source dataset directly; useful for old checkpoint paths')
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error('samples must be positive')
    print(__import__('json').dumps(evaluate(args.checkpoint,args.samples,args.dataset), indent=2))
