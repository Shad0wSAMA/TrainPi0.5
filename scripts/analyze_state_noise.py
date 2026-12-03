"""Paired held-out loss measurements under normalized proprioception noise."""
import argparse
import gc
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from scripts.analyze_training import save_csv
from scripts.training import ROOT, TASKS, configure_environment


def main():
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.scripts.lerobot_train import _preprocess_dataset_batch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='20261202_230730')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--policy', choices=('all', 'smolvla', 'act'), default='all')
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('samples must be positive')
    configure_environment()
    os.environ['HF_HUB_OFFLINE'] = '1'
    torch.set_num_threads(4)
    output = ROOT/'outputs'/f'training_analysis_{args.run}'
    output.mkdir(parents=True, exist_ok=True)
    levels = [0., .1, .2, .3, .5, 1.]
    summary_path = output/'state_noise_summary.json'
    results = json.loads(summary_path.read_text()) if args.policy != 'all' and summary_path.exists() else {}
    policies = ('smolvla', 'act') if args.policy == 'all' else (args.policy,)
    for policy_name in policies:
        for task in TASKS:
            checkpoint = ROOT/'outputs'/f'{policy_name}_state_aug_{args.run}'/task/'checkpoints/020000/pretrained_model'
            cfg = TrainPipelineConfig.from_pretrained(checkpoint, cli_args=[])
            cfg.policy.device = 'cuda'
            if policy_name == 'smolvla':
                cfg.policy.load_vlm_weights = False
            _, dataset = make_train_eval_datasets(cfg)
            cls = SmolVLAPolicy if policy_name == 'smolvla' else ACTPolicy
            policy = cls.from_pretrained(checkpoint, config=cfg.policy).cuda().eval()
            pre, _ = make_pre_post_processors(policy.config, pretrained_path=checkpoint,
                preprocessor_overrides={'device_processor': {'device': 'cuda'}})
            indices = np.linspace(0, len(dataset)-1, min(args.samples, len(dataset)), dtype=int)
            conditions = [str(level) for level in levels]+['zero_state', 'shuffled_wrist', 'shuffled_all_images']
            losses = {name: [] for name in conditions}
            rows = []
            for sample, index in enumerate(indices):
                batch = default_collate([dataset[int(index)]])
                clean = _preprocess_dataset_batch(batch, dataset.meta.camera_keys, cfg.rename_map, pre)
                partner_index = int(indices[(sample+len(indices)//2) % len(indices)])
                partner_batch = default_collate([dataset[partner_index]])
                partner = _preprocess_dataset_batch(partner_batch, dataset.meta.camera_keys, cfg.rename_map, pre)
                state = clean['observation.state']
                generator = torch.Generator(device=state.device).manual_seed(7751+sample)
                perturbation = torch.randn(state.shape, device=state.device, dtype=state.dtype, generator=generator)
                for condition in conditions:
                    processed = dict(clean)
                    if condition == 'zero_state':
                        processed['observation.state'] = torch.zeros_like(state)
                    elif condition.startswith('shuffled_'):
                        cameras = [key for key in clean if key.startswith('observation.images.') and not key.endswith('_is_pad')]
                        if condition == 'shuffled_wrist':
                            cameras = [key for key in cameras if key.endswith(('camera2', 'camera3', 'left_wrist', 'right_wrist'))]
                        assert len(cameras) == (2 if condition == 'shuffled_wrist' else 3), cameras
                        for key in cameras:
                            processed[key] = partner[key]
                    else:
                        processed['observation.state'] = state + float(condition)*perturbation
                    # Keep flow-matching time and action noise paired across conditions.
                    torch.manual_seed(1126+sample)
                    torch.cuda.manual_seed_all(1126+sample)
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                        loss, _ = policy(processed)
                    value = float(loss)
                    assert np.isfinite(value)
                    losses[condition].append(value)
                    rows.append([int(index), condition, value])
            baseline = np.asarray(losses['0.0'])
            summary = {}
            for condition, values in losses.items():
                values = np.asarray(values)
                summary[condition] = {'loss_mean': float(values.mean()),
                    'loss_std_across_frames': float(values.std()),
                    'delta_mean': float((values-baseline).mean()),
                    'increase_percent': float((values.mean()/baseline.mean()-1)*100)}
            results[f'{policy_name}/{task}'] = {'samples': len(indices),
                'eval_episodes': dataset.episodes, 'sample_indices': indices.tolist(), 'conditions': summary}
            save_csv(output/f'{policy_name}_{task}_state_noise.csv', ['eval_index', 'condition', 'loss'], rows)
            (output/'state_noise_summary.json').write_text(json.dumps(results, indent=2))
            print(policy_name, task, json.dumps(summary), flush=True)
            del policy, dataset, pre, clean, partner, processed
            gc.collect()
            torch.cuda.empty_cache()
    plot_results(results, output)


def plot_results(results, output):
    levels = [0., .1, .2, .3, .5, 1.]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    for row, policy_name in enumerate(('smolvla', 'act')):
        for col, task in enumerate(TASKS):
            ax = axes[row, col]
            values = results[f'{policy_name}/{task}']['conditions']
            ratios = [values[str(level)]['loss_mean']/values['0.0']['loss_mean'] for level in levels]
            ax.plot(levels, ratios, 'o-', color='#2563eb')
            ax.axhline(1, color='#64748b', ls='--', lw=.8)
            ax.set(title=f'{policy_name.upper()} / {task}', xlabel='State noise std (normalized)', ylabel='Loss / clean-input loss')
            ax.grid(alpha=.2)
            ax.set_ylim(.9, 3.1)
    samples = next(iter(results.values()))['samples']
    fig.suptitle(f'State noise robustness, {samples} uniformly sampled held-out frames per model\nPaired random seeds, all 12 state dimensions perturbed, eval mode')
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(output/'state_noise_robustness.png', dpi=160)
    fig.savefig(output/'state_noise_robustness.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
