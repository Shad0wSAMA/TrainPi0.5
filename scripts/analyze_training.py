"""Plot a completed eight-model run and evaluate held-out action trajectories."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.training import ROOT, TASKS, NAMES, configure_environment, stats_cache_path


def save_csv(path, header, rows):
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def loss_plots(run, output):
    summary = {}
    for policy in ('smolvla', 'act'):
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        for task, ax in zip(TASKS, axes.flat):
            checkpoint = ROOT/'outputs'/f'{policy}_state_aug_{run}'/task/'checkpoints/020000/pretrained_model'
            candidates = []
            for command_file in (ROOT/'logs'/policy/task).glob('command_*.json'):
                command = json.loads(command_file.read_text())['command']
                if f'--output_dir={checkpoint.parents[2]}' in command:
                    candidates.append(command_file)
            command_file = sorted(candidates)[-1]
            stamp = command_file.stem.removeprefix('command_')
            log_dir = command_file.parent
            rows = [json.loads(line) for line in (log_dir/f'metrics_{stamp}.jsonl').read_text().splitlines()]
            steps = np.array([row['micro_step'] for row in rows])
            values = np.array([row['loss'] for row in rows])
            eval_rows = [(int(step), float(loss)) for step, loss in re.findall(
                r'step (\d+): eval_loss=([\d.eE+-]+)', (log_dir/f'train_{stamp}.log').read_text())]
            assert len(rows) == 20000 and len(eval_rows) == 20, (policy, task, len(rows), len(eval_rows))
            ax.plot(steps, values, alpha=.12, lw=.4, color='#2563eb')
            ax.plot(steps[99:], np.convolve(values, np.ones(100)/100, mode='valid'),
                    lw=1.3, color='#2563eb', label='Train loss, trailing 100 steps')
            if policy == 'act':
                l1 = np.array([row['l1_loss'] for row in rows])
                ax.plot(steps[99:], np.convolve(l1, np.ones(100)/100, mode='valid'),
                        lw=1, color='#16a34a', label='Train L1, trailing 100 steps')
            ax.plot(*np.array(eval_rows).T, 'o-', ms=3, color='#e76f32', label='Held-out eval loss')
            ax.set(title=f'{task}', xlabel='Optimizer step', ylabel='Loss (log scale)', yscale='log')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
            best = min(eval_rows, key=lambda row: row[1])
            summary[f'{policy}/{task}'] = {
                'train_last_1000_mean': float(values[-1000:].mean()),
                'eval_first': eval_rows[0][1], 'eval_last': eval_rows[-1][1],
                'eval_best': best[1], 'eval_best_step': best[0],
                'eval_last_over_best': eval_rows[-1][1]/best[1],
                'train_early_1000_mean': float(values[:1000].mean())}
            save_csv(output/f'{policy}_{task}_loss.csv', ['step', 'train_loss'], zip(steps, values))
            save_csv(output/f'{policy}_{task}_eval_loss.csv', ['step', 'eval_loss'], eval_rows)
        objective = 'flow matching' if policy == 'smolvla' else 'train total = L1 + weighted KL, eval = L1'
        fig.suptitle(f'{policy.upper()} training and held-out loss | {objective}\nTrain uses state augmentation, eval uses clean state on the first 96 held-out frames/task')
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(output/f'{policy}_loss.png', dpi=160)
        fig.savefig(output/f'{policy}_loss.pdf')
        plt.close(fig)
    return summary


def trajectory_plot(target, predicted, state, episode, policy, task, output, fps):
    fig, axes = plt.subplots(6, 2, figsize=(16, 17), sharex=True)
    t = np.arange(len(target))/fps
    for i, name in enumerate(NAMES):
        ax = axes[i % 6, i // 6]
        ax.plot(t, target[:, i], label='Recorded action', lw=1.4, color='#2563eb')
        ax.plot(t, predicted[:, i], label='Predicted action', lw=1.1, color='#e76f32')
        ax.plot(t, state[:, i], label='Recorded state', lw=.8, color='#64748b', alpha=.55)
        mae = np.abs(predicted[:, i]-target[:, i]).mean()
        ax.set_title(f'{name} | MAE {mae:.2f}', fontsize=10)
        ax.grid(alpha=.2)
        if i in (0, 6):
            ax.legend(fontsize=8)
        if i % 6 == 5:
            ax.set_xlabel('Episode time (s)')
    fig.suptitle(f'{policy.upper()} / {task} / held-out episode {episode}\nOffline recorded observations, replanning every 10 frames, recorded action units')
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(output/f'{policy}_{task}_episode_{episode}.png', dpi=140)
    plt.close(fig)


def evaluate_trajectories(run, output):
    import torch
    from torch.utils.data._utils.collate import default_collate
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.scripts.lerobot_train import _preprocess_dataset_batch

    torch.set_num_threads(4)
    summary = {}
    for policy_name in ('smolvla', 'act'):
        for task in TASKS:
            torch.manual_seed(1126)
            checkpoint = ROOT/'outputs'/f'{policy_name}_state_aug_{run}'/task/'checkpoints/020000/pretrained_model'
            cfg = TrainPipelineConfig.from_pretrained(checkpoint, cli_args=[])
            cfg.policy.device = 'cuda'
            if policy_name == 'smolvla':
                cfg.policy.load_vlm_weights = False
            _, dataset = make_train_eval_datasets(cfg)
            assert dataset is not None
            cls = SmolVLAPolicy if policy_name == 'smolvla' else ACTPolicy
            policy = cls.from_pretrained(checkpoint, config=cfg.policy).cuda().eval()
            pre, post = make_pre_post_processors(policy.config, pretrained_path=checkpoint,
                preprocessor_overrides={'device_processor': {'device': 'cuda'}})
            raw = dataset.hf_dataset
            episode_ids = np.asarray(raw['episode_index'])
            episodes = sorted(set(episode_ids.tolist()))
            chosen = [episodes[i] for i in np.linspace(0, len(episodes)-1, 3, dtype=int)]
            all_target, all_prediction, all_state = [], [], []
            episode_results = []
            boundary_jumps, within_chunk_jumps = [], []
            for episode in chosen:
                indices = np.flatnonzero(episode_ids == episode)
                target = np.asarray([dataset.get_raw_item(int(i))['action'] for i in indices], dtype=float)
                state = np.asarray([dataset.get_raw_item(int(i))['observation.state'] for i in indices], dtype=float)
                prediction = np.empty_like(target)
                policy.reset()
                for offset in range(0, len(indices), 10):
                    batch = default_collate([dataset[int(indices[offset])]])
                    processed = _preprocess_dataset_batch(batch, dataset.meta.camera_keys, cfg.rename_map, pre)
                    count = min(10, len(indices)-offset)
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                        actions = policy.predict_action_chunk(processed)[0, :count]
                        prediction[offset:offset+count] = post(actions).float().cpu().numpy()
                assert np.isfinite(prediction).all()
                jumps = np.abs(np.diff(prediction[:, 6:11], axis=0)).mean(1)
                boundaries = np.arange(1, len(prediction)) % 10 == 0
                boundary_jumps.extend(jumps[boundaries])
                within_chunk_jumps.extend(jumps[~boundaries])
                trajectory_plot(target, prediction, state, episode, policy_name, task, output, dataset.fps)
                save_csv(output/f'{policy_name}_{task}_episode_{episode}.csv',
                    ['frame']+[f'action_{name}' for name in NAMES]+[f'prediction_{name}' for name in NAMES]+[f'state_{name}' for name in NAMES],
                    ([i, *target[i], *prediction[i], *state[i]] for i in range(len(target))))
                all_target.append(target)
                all_prediction.append(prediction)
                all_state.append(state)
                episode_results.append({'episode': episode, 'frames': len(target),
                    'joint_mae': np.abs(target-prediction).mean(0).tolist()})
                print(f'{policy_name}/{task} episode {episode} evaluated ({len(target)} frames)', flush=True)
            target, prediction, state = map(np.concatenate, (all_target, all_prediction, all_state))
            stats = json.loads(stats_cache_path(Path(cfg.dataset.root), cfg.dataset.eval_split).read_text())['stats']['action']
            mean = np.asarray(stats['mean'])
            error = prediction-target
            result = {'eval_episodes': episodes, 'selected_episodes': chosen, 'frames': len(target),
                'joint_names': NAMES, 'episodes': episode_results,
                'replan_boundary_jump': float(np.mean(boundary_jumps)),
                'within_chunk_jump': float(np.mean(within_chunk_jumps)),
                'joint_mae': np.abs(error).mean(0).tolist(),
                'joint_rmse': np.sqrt((error**2).mean(0)).tolist(),
                'mean_action_baseline_mae': np.abs(target-mean).mean(0).tolist(),
                'state_baseline_mae': np.abs(target-state).mean(0).tolist(),
                'target_std': target.std(0).tolist(), 'prediction_std': prediction.std(0).tolist(),
                'right_arm_mae': float(np.abs(error[:, 6:11]).mean()),
                'left_arm_mae': float(np.abs(error[:, :5]).mean()),
                'right_mean_baseline_mae': float(np.abs(target[:, 6:11]-mean[6:11]).mean()),
                'gripper_accuracy': {side: float(((prediction[:, i]>=25)==(target[:, i]>=25)).mean()) for side, i in [('left', 5), ('right', 11)]}}
            summary[f'{policy_name}/{task}'] = result
            (output/'trajectory_summary.json').write_text(json.dumps(summary, indent=2))
            del policy, dataset, pre, post, raw
            gc.collect()
            torch.cuda.empty_cache()
    return summary



def comparison_plots(output):
    summary = json.loads((output/'trajectory_summary.json').read_text())
    for task in TASKS:
        episode = summary[f'smolvla/{task}']['selected_episodes'][1]
        smol = np.loadtxt(output/f'smolvla_{task}_episode_{episode}.csv', delimiter=',', skiprows=1)
        act = np.loadtxt(output/f'act_{task}_episode_{episode}.csv', delimiter=',', skiprows=1)
        assert np.array_equal(smol[:, :13], act[:, :13])
        fig, axes = plt.subplots(3, 2, figsize=(15, 11), sharex=True)
        for i, ax in zip(range(6, 12), axes.flat):
            ax.plot(smol[:, 0]/30, smol[:, 1+i], label='Recorded action', color='#2563eb', lw=1.6)
            ax.plot(smol[:, 0]/30, smol[:, 13+i], label='SmolVLA', color='#e76f32', lw=1.1)
            ax.plot(act[:, 0]/30, act[:, 13+i], label='ACT', color='#16a34a', lw=1.1)
            ax.set_title(NAMES[i])
            ax.set_xlabel('Episode time (s)')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle(f'{task} | held-out episode {episode} | right arm and gripper\nRecorded action units, offline observations, execute 10 predictions per inference')
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(output/f'{task}_right_arm_comparison.png', dpi=160)
        plt.close(fig)
    save_csv(output/'model_summary.csv',
        ['model', 'frames', 'right_arm_mae', 'left_arm_mae', 'right_gripper_mae',
         'right_gripper_accuracy', 'right_mean_baseline_mae'],
        ([key, row['frames'], row['right_arm_mae'], row['left_arm_mae'],
          row['joint_mae'][11], row['gripper_accuracy']['right'], row['right_mean_baseline_mae']]
         for key, row in summary.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='20261202_230730')
    args = parser.parse_args()
    configure_environment()
    os.environ['HF_HUB_OFFLINE'] = '1'
    output = ROOT/'outputs'/f'training_analysis_{args.run}'
    output.mkdir(parents=True, exist_ok=True)
    loss = loss_plots(args.run, output)
    (output/'loss_summary.json').write_text(json.dumps(loss, indent=2))
    trajectories = evaluate_trajectories(args.run, output)
    comparison_plots(output)
    keys = list(trajectories)
    matrix = np.array([trajectories[key]['joint_mae'] for key in keys])
    fig, ax = plt.subplots(figsize=(16, 7))
    picture = ax.imshow(matrix, aspect='auto', cmap='YlOrRd')
    ax.set_xticks(range(12), [name.replace('.pos', '') for name in NAMES], rotation=40, ha='right')
    ax.set_yticks(range(8), keys)
    for row in range(8):
        for col in range(12):
            ax.text(col, row, f'{matrix[row,col]:.1f}', ha='center', va='center', fontsize=9)
    fig.colorbar(picture, ax=ax, label='MAE in recorded action units')
    ax.set_title('Final checkpoint joint errors | three held-out episodes per task | execute 10 actions per prediction')
    fig.tight_layout()
    fig.savefig(output/'joint_mae_overview.png', dpi=160)
    plt.close(fig)
    print(f'Analysis complete: {output}', flush=True)


if __name__ == '__main__':
    main()
