"""Single-H200 local-data SmolVLA / ACT training for four independent tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/data_1202"
STATS_CACHE = ROOT / ".cache/dataset_metadata"
WEIGHTS = ROOT / "models/smolvla_base"
TASKS = ("table", "box", "bin", "light")
CAMERAS = {"observation.images.head": "observation.images.camera1",
           "observation.images.left_wrist": "observation.images.camera2",
           "observation.images.right_wrist": "observation.images.camera3"}
NAMES = [f"{side}_{joint}.pos" for side in ("left", "right") for joint in
         ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
SMOL_INPUT_FEATURES = {"observation.state": {"type": "STATE", "shape": [12]},
    **{key: {"type": "VISUAL", "shape": [3, 480, 640]} for key in CAMERAS.values()}}


def smolvla_encoder_size(args):
    # SmolVLM's pixel shuffle expects a square patch grid divisible by scale_factor=4.
    # The pinned backbone has 16-pixel patches, so the square side must be a multiple of 64.
    side = math.ceil(max(getattr(args, "image_width", 256), getattr(args, "image_height", 256)) / 64) * 64
    return [side, side]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def configure_environment():
    # Keep caches within this workspace and prevent network telemetry/uploads.
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("PYTHONUTF8", "1")


def sources(parent=SOURCE):
    result = sorted(p.parent.parent for p in Path(parent).glob("*/meta/info.json"))
    if not result:
        raise ValueError(f"No LeRobot datasets under {parent}")
    return result


def validate_schema(info):
    if info["codebase_version"] != "v3.0" or info["fps"] != 30:
        raise ValueError("Expected LeRobot v3.0 at 30 FPS")
    for key in ("action", "observation.state"):
        if (info["features"][key]["shape"] != [12] or info["features"][key]["names"] != NAMES
                or info["features"][key]["dtype"] != "float32"):
            raise ValueError(f"Wrong joint order/dimension for {key}")
    if set(k for k, v in info["features"].items() if v["dtype"] == "video") != set(CAMERAS):
        raise ValueError("Expected head, left_wrist and right_wrist cameras")
    if any(info["features"][key]["shape"] != [480, 640, 3] for key in CAMERAS):
        raise ValueError("Expected three RGB 480x640 cameras")


def audit(root):
    import numpy as np
    import pyarrow.parquet as pq
    from scripts.pipeline import _dataset_index_issues

    root = Path(root)
    info = read_json(root / "meta/info.json")
    validate_schema(info)
    if _dataset_index_issues(root):
        raise ValueError(f"Non-global dataset indices in {root}; source is left unchanged")
    arrays = {k: [] for k in ("action", "observation.state")}
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        for key in arrays:
            values = np.asarray(table[key].to_pylist(), dtype=np.float32)
            if values.shape != (len(table), 12) or not np.isfinite(values).all():
                raise ValueError(f"Invalid/nonfinite {key}: {path}")
            arrays[key].append(values)
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    if len(arrays["action"]) != info["total_frames"]:
        raise ValueError("Frame count mismatch")
    episodes = [row for p in sorted((root / "meta/episodes").rglob("*.parquet"))
                for row in pq.read_table(p).to_pylist()]
    for ep in episodes:
        if ep["length"] <= 0:
            raise ValueError("Empty episode")
        data_path = root / info["data_path"].format(chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"])
        if not data_path.is_file():
            raise ValueError(f"Missing data file {data_path}")
        for key in CAMERAS:
            video = root / info["video_path"].format(video_key=key,
                chunk_index=ep[f"videos/{key}/chunk_index"], file_index=ep[f"videos/{key}/file_index"])
            if not video.is_file():
                raise ValueError(f"Missing video {video}")
    report = {"root": str(root), "episodes": info["total_episodes"], "frames": info["total_frames"],
              "fps": info["fps"], "grippers": {}}
    for side, index in (("left", 5), ("right", 11)):
        a, s = arrays["action"][:, index], arrays["observation.state"][:, index]
        if min(a.min(), s.min()) < -1 or max(a.max(), s.max()) > 101:
            raise ValueError(f"{side} gripper outside normalized 0..100 range")
        report["grippers"][side] = {"action_min": float(a.min()), "action_max": float(a.max()),
            "open_fraction": float((a >= 25).mean()), "state_min": float(s.min()), "state_max": float(s.max()),
            "action_state_mae": float(np.abs(a-s).mean())}
    return report, arrays


def source_fingerprint(roots):
    digest = hashlib.sha256()
    # Hash all metadata and parquet contents. Video identity uses path/size/mtime to avoid rereading GBs.
    for root in roots:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                digest.update(f"{root.name}/{p.relative_to(root).as_posix()}".encode())
                if p.suffix in (".json", ".parquet"):
                    digest.update(p.read_bytes())
                else:
                    digest.update(f"{p.stat().st_size}:{p.stat().st_mtime_ns}".encode())
    return digest.hexdigest()


def task_dataset(task, parent=SOURCE):
    return Path(parent) / f"recording_dual_so101_{task}"


def stats_cache_path(source, eval_split=.1):
    source = Path(source).resolve()
    key = hashlib.sha256(str(source).encode()).hexdigest()[:12]
    return STATS_CACHE / f"{source.name}_{key}_eval_{eval_split:.12g}.json"


def prepare_one(source, eval_split=.1):
    """Validate a source in place and cache only training statistics, never dataset files."""
    source = Path(source).resolve()
    if not 0 <= eval_split < 1:
        raise ValueError("eval_split must be in [0,1)")
    fingerprint = source_fingerprint([source])
    manifest = stats_cache_path(source, eval_split)
    if manifest.resolve().is_relative_to(source):
        raise ValueError("Training statistics cache must stay outside the read-only source dataset")
    if manifest.is_file():
        try:
            cached = read_json(manifest)
        except json.JSONDecodeError:
            cached = {}
        if cached.get("format_version") == 1 and cached.get("source_fingerprint") == fingerprint and cached.get("eval_split") == eval_split:
            return cached["report"]
    report, arrays = audit(source)
    import numpy as np
    import pyarrow.parquet as pq
    episode_rows = [row for p in sorted((source / "meta/episodes").rglob("*.parquet"))
                    for row in pq.read_table(p).to_pylist()]
    episode_rows.sort(key=lambda row: row["episode_index"])
    task_groups = {}
    for episode in episode_rows:
        key = episode["tasks"][0] if episode.get("tasks") else ""
        task_groups.setdefault(key, []).append(episode)
    training = []
    for episodes in task_groups.values():
        training.extend(episodes[:len(episodes)-math.ceil(len(episodes)*eval_split)])
    if not training:
        raise ValueError("No training episodes remain")
    selected = np.zeros(len(arrays["action"]), dtype=bool)
    for episode in training:
        selected[episode["dataset_from_index"]:episode["dataset_to_index"]] = True
    stats = {}
    for key, values in arrays.items():
        v = values[selected].astype(np.float64)
        stats[key] = {"min": v.min(0).tolist(), "max": v.max(0).tolist(),
            "mean": v.mean(0).tolist(), "std": v.std(0).tolist(), "count": [len(v)],
            "q01": np.quantile(v, .01, axis=0).tolist(), "q99": np.quantile(v, .99, axis=0).tolist()}
    payload = {"format_version": 1, "source_root": str(source), "source_fingerprint": fingerprint, "stats": stats,
        "report": report, "camera_map": CAMERAS, "joint_names": NAMES,
        "eval_split": eval_split, "normalization_train_episodes": sorted(ep["episode_index"] for ep in training),
        "gripper_semantics": "recorded leader trigger; >=25 open, <25 close; preserve continuous labels"}
    temporary = manifest.with_name(f".{manifest.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        write_json(temporary, payload)
        os.replace(temporary, manifest)
    finally:
        temporary.unlink(missing_ok=True)
    return report


def prepare(parent=SOURCE, eval_split=.1):
    return {task: prepare_one(task_dataset(task, parent), eval_split) for task in TASKS}


def download():
    from huggingface_hub import snapshot_download
    snapshot_download("lerobot/smolvla_base", revision="5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6", local_dir=WEIGHTS,
        allow_patterns=["*.json", "*.safetensors", "README.md"])
    # VLM weights are already part of SmolVLA. Cache only configuration/tokenizer/processor files.
    vlm_cache = snapshot_download("HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.py"])
    write_json(ROOT / "reports/model_sources.json", {
        "smolvla": "lerobot/smolvla_base@5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6",
        "vlm": f"HuggingFaceTB/SmolVLM2-500M-Video-Instruct@{Path(vlm_cache).name}",
        "lerobot": "https://github.com/Shad0wSAMA/lerobot.git@8d1745b827e17ffd8cdd258b0f7ff62a41ed86f4"})


def check_smolvla_cache(config_path):
    """Check backbone metadata separately from the local policy weights."""
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer
    model_id = read_json(config_path).get('vlm_model_name', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct')
    try:
        for loader in (AutoConfig, AutoProcessor, AutoTokenizer):
            loader.from_pretrained(model_id, local_files_only=True)
    except OSError as error:
        raise ValueError(
            f'SmolVLA weights are local, but backbone config/tokenizer/processor files are missing: {model_id}. '
            f'Current HF_HOME={os.environ.get("HF_HOME")}. '
            'Before training, run in this same environment: '
            'HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 venv/bin/python -m scripts.training download. '
            'This also caches backbone metadata; it does not download separate VLM weights.'
        ) from error


def doctor():
    import importlib.metadata as metadata
    import torch
    import av
    result = {"python": sys.version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "av": av.__version__,
        "packages": {p: metadata.version(p) for p in ("lerobot", "transformers", "accelerate", "datasets")}}
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; install CUDA PyTorch before training")
    # This catches unsupported Blackwell architectures even if is_available() succeeds.
    x = torch.randn(128, 128, device="cuda")
    (x @ x).sum().item()
    result.update(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
        bf16=torch.cuda.is_bf16_supported(), vram_gb=torch.cuda.get_device_properties(0).total_memory / 2**30)
    write_json(ROOT / "reports/doctor.json", result)
    return result


def train_command(args):
    if args.resume:
        entry = "scripts.train_act" if getattr(args, "policy", "smolvla") == "act" else "scripts.train_smolvla"
        command = [sys.executable, "-m", entry, f"--config_path={args.resume.resolve()}",
                   "--resume=true", f"--steps={args.steps}", f"--save_freq={args.save_freq}"]
        for argument, flag, explicit in (("batch_size", "batch_size", "batch_size_explicit"),
                                         ("workers", "num_workers", "workers_explicit"),
                                         ("accumulation", "accelerator.gradient_accumulation.steps", "accumulation_explicit")):
            if getattr(args, explicit, False):
                command.append(f"--{flag}={getattr(args, argument)}")
        if getattr(args, "dataset", None) is not None:
            command.append(f"--dataset.root={args.dataset.resolve()}")
        if getattr(args, "policy", "smolvla") == "smolvla":
            command.append(f"--policy.resize_imgs_with_padding={json.dumps(smolvla_encoder_size(args), separators=(',', ':'))}")
        return command
    if getattr(args, "policy", "smolvla") == "act":
        return act_train_command(args)
    return [sys.executable, "-u", "-m", "scripts.train_smolvla",
        f"--dataset.repo_id=local/{args.dataset.name}", f"--dataset.root={args.dataset.resolve()}",
        f"--dataset.video_backend={getattr(args, 'video_backend', 'pyav')}", "--dataset.use_imagenet_stats=false",
        f"--dataset.eval_split={args.eval_split}",
        f"--policy.path={WEIGHTS.resolve()}",
        f"--policy.input_features={json.dumps(SMOL_INPUT_FEATURES, separators=(',', ':'))}", "--policy.output_features=null",
        "--policy.load_vlm_weights=false",
        f"--policy.resize_imgs_with_padding={json.dumps(smolvla_encoder_size(args), separators=(',', ':'))}",
        "--policy.device=cuda", f"--policy.freeze_vision_encoder={str(not getattr(args, 'full_finetune', False)).lower()}", f"--policy.train_expert_only={str(not getattr(args, 'full_finetune', False)).lower()}",
        f"--policy.chunk_size={args.chunk_size}", f"--policy.n_action_steps={min(10,args.chunk_size)}",
        "--policy.push_to_hub=false", "--policy.compile_model=false",
        f"--policy.optimizer_lr={args.lr}", f"--policy.scheduler_decay_steps={args.steps}",
        f"--policy.scheduler_warmup_steps={min(1000,max(1,args.steps//10))}",
        "--accelerator.mixed_precision=bf16",
        f"--accelerator.gradient_accumulation.steps={args.accumulation}",
        f"--rename_map={json.dumps(CAMERAS, separators=(',', ':'))}",
        f"--output_dir={args.output.resolve()}", "--job_name=smolvla_data1126_h200",
        f"--steps={args.steps}", f"--batch_size={args.batch_size}", f"--num_workers={args.workers}",
        "--prefetch_factor=2", "--dataloader_multiprocessing_context=spawn",
        "--trackio.enable=false", "--env_eval_freq=0", f"--eval_steps={args.eval_freq}",
        "--max_eval_samples=96", f"--log_freq={args.log_freq}", f"--save_freq={args.save_freq}", "--seed=1126"]


def act_train_command(args):
    return [sys.executable, "-u", "-m", "scripts.train_act",
        f"--dataset.repo_id=local/{args.dataset.name}", f"--dataset.root={args.dataset.resolve()}",
        f"--dataset.video_backend={getattr(args, 'video_backend', 'pyav')}", "--dataset.use_imagenet_stats=true",
        f"--dataset.eval_split={args.eval_split}", "--policy.type=act", "--policy.device=cuda",
        f"--policy.chunk_size={args.chunk_size}", f"--policy.n_action_steps={min(10,args.chunk_size)}",
        f"--policy.optimizer_lr={args.lr}", "--policy.push_to_hub=false",
        "--accelerator.mixed_precision=bf16", f"--accelerator.gradient_accumulation.steps={args.accumulation}",
        f"--output_dir={args.output.resolve()}", f"--steps={args.steps}", f"--batch_size={args.batch_size}",
        f"--num_workers={args.workers}", "--prefetch_factor=2", "--dataloader_multiprocessing_context=spawn",
        "--trackio.enable=false", "--env_eval_freq=0", f"--eval_steps={args.eval_freq}", "--max_eval_samples=96",
        f"--log_freq={args.log_freq}", f"--save_freq={args.save_freq}", "--seed=1126", "--job_name=act_data1126_h200"]


def run_training(args, extra):
    if args.resume:
        path = args.resume.resolve()
        if path.is_dir():
            path = path / "checkpoints/latest.json" if (path / "checkpoints/latest.json").is_file() else path / "train_config.json"
        payload = read_json(path)
        if "checkpoint" in payload and "config" in payload:
            path = path.parent / payload["config"]
        args.resume = path
        saved = read_json(path)
        if getattr(args, "policy_explicit", False) and args.policy != saved["policy"]["type"]:
            raise ValueError(f"Requested {args.policy} but resume checkpoint is {saved['policy']['type']}; select the correct model checkpoint")
        args.policy = saved["policy"]["type"]
        args.output = Path(saved["output_dir"])
        recorded = Path(saved["dataset"]["root"])
        if not getattr(args, "dataset_explicit", False):
            task = next((task for task in TASKS if recorded.name in (task, f"recording_dual_so101_{task}")), None)
            args.dataset = task_dataset(task, getattr(args, "source", SOURCE)) if task else recorded
        args.eval_split = saved["dataset"].get("eval_split", 0.0)
    command = train_command(args) + extra
    print(subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        return
    if not args.resume:
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}. Use --resume or a new --output.")
        if args.policy == "smolvla" and not (WEIGHTS / "model.safetensors").exists():
            raise ValueError("Missing SmolVLA weights. Run download first.")
    if args.policy == 'smolvla':
        check_smolvla_cache(args.resume.parent / 'config.json' if args.resume else WEIGHTS / 'config.json')
    prepare_one(args.dataset, args.eval_split)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "logs" / args.policy / args.output.name
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SMOLVLA_METRICS_PATH"] = str(log_dir / f"metrics_{stamp}.jsonl")
    os.environ["POLICY_IMAGE_SIZE"] = f"{args.image_height},{args.image_width}"
    os.environ["TRAIN_DATA_STATS_PATH"] = str(stats_cache_path(args.dataset, args.eval_split).resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    from dataclasses import asdict
    from scripts.state_augmentation import StateAugmentation
    write_json(log_dir / f"command_{stamp}.json", {"command": command,
        "target_image_size": [args.image_height, args.image_width],
        "dataset_root": str(args.dataset.resolve()),
        "training_statistics": os.environ["TRAIN_DATA_STATS_PATH"],
        "state_augmentation": asdict(StateAugmentation.from_environment()),
        "smolvla_encoder_size": smolvla_encoder_size(args) if args.policy == "smolvla" else None})
    with (log_dir / f"train_{stamp}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   encoding="utf-8", errors="replace", env=os.environ.copy())
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
        result = process.wait()
    if result:
        raise SystemExit(result)


def main():
    configure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("doctor", "audit", "prepare", "download", "download-act", "train", "train-all", "benchmark", "status"))
    parser.add_argument("--policy", choices=("smolvla", "act"), default="smolvla")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--video-backend", choices=("pyav", "torchcodec"), default="pyav")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--dataset", type=Path, help="Read an existing single-task dataset directly; never copies files")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    for name, default in (("steps", 20000), ("workers", 8), ("accumulation", 1),
                          ("log-freq", 20), ("save-freq", 5000), ("eval-freq", 1000)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--eval-split", type=float, default=.1)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--image-width", type=int, default=256, help="Both policies: resize before normalization")
    parser.add_argument("--image-height", type=int, default=256, help="Both policies: resize before normalization")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full-finetune", action="store_true", help="SmolVLA only: unfreeze VLM (use a smaller batch)")
    args, extra = parser.parse_known_args()
    for name in ("policy", "batch_size", "workers", "accumulation", "dataset"):
        flag = "--" + name.replace("_", "-")
        setattr(args, name + "_explicit", any(token == flag or token.startswith(flag + "=") for token in sys.argv[1:]))
    args.batch_size = args.batch_size if args.batch_size is not None else 64
    args.chunk_size = args.chunk_size if args.chunk_size is not None else (100 if args.policy == "act" else 40)
    args.lr = args.lr if args.lr is not None else (1e-5 if args.policy == "act" else 1e-4)
    if extra and args.action not in ("train", "train-all"):
        parser.error(f"Unknown arguments: {extra}")
    if min(args.steps, args.batch_size, args.accumulation, args.chunk_size) <= 0 or args.workers < 0:
        parser.error("steps/batch/accumulation/chunk must be positive; workers must be nonnegative")
    if min(args.image_width, args.image_height) <= 0:
        parser.error("image dimensions must be positive")
    if not 0 <= args.eval_split < 1:
        parser.error("eval-split must be in [0,1)")
    if args.full_finetune and args.policy != "smolvla":
        parser.error("--full-finetune is only supported for SmolVLA")
    if args.action == "doctor":
        print(json.dumps(doctor(), indent=2))
    elif args.action == "audit":
        reports = [audit(p)[0] for p in sources(args.source)]
        write_json(ROOT / "reports/data1126_audit.json", reports)
        print(json.dumps(reports, indent=2))
    elif args.action == "prepare":
        if args.task:
            result = prepare_one(args.dataset or task_dataset(args.task, args.source), args.eval_split)
        else:
            if args.dataset:
                parser.error("prepare --dataset requires --task; prepare without --dataset reads all source tasks")
            result = prepare(args.source, args.eval_split)
        print(json.dumps(result, indent=2))
    elif args.action == "download":
        download()
    elif args.action == "download-act":
        from torchvision.models import ResNet18_Weights
        ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
    elif args.action == "benchmark":
        import copy
        stamp = time.strftime("%Y%m%d_%H%M%S")
        results = []
        trials = ((32, 4), (64, 8), (64, 16))
        for batch_size, workers in trials:
            trial = copy.copy(args)
            trial.dataset = args.dataset or task_dataset(args.task or "bin", args.source)
            trial.output = ROOT / "outputs" / f"benchmark_{stamp}_b{batch_size}_w{workers}"
            trial.batch_size, trial.workers = batch_size, workers
            trial.steps, trial.accumulation = 20, 1
            trial.eval_split, trial.eval_freq, trial.log_freq = .1, 0, 5
            started = time.perf_counter()
            run_training(trial, ["--save_checkpoint=false"])
            metrics_file = sorted((ROOT / "logs" / args.policy / trial.output.name).glob("metrics_*.jsonl"))[-1]
            rows = [json.loads(line) for line in metrics_file.read_text().splitlines()][5:]
            step_times = [b["wall_time"]-a["wall_time"] for a,b in zip(rows, rows[1:])]
            mean_step = sum(step_times)/len(step_times)
            results.append({"batch_size": batch_size, "workers": workers, "steady_step_s": mean_step,
                "samples_per_s": batch_size/mean_step, "peak_vram_gb": max(r["peak_vram_gb"] for r in rows),
                "startup_and_train_s": time.perf_counter()-started, "metrics": str(metrics_file)})
            write_json(ROOT / f"reports/benchmark_{args.policy}.json", results)
        print(json.dumps(results, indent=2))
    elif args.action == "status":
        status = ROOT / f"reports/train_queue_{args.policy}.json"
        state = read_json(status) if status.is_file() else {"state": "not started"}
        print(json.dumps(state, indent=2))
        for task in TASKS:
            if state.get("tasks", {}).get(task, {}).get("state") not in ("running", "completed", "paused"):
                continue
            directory = ROOT / "logs" / args.policy / task
            metrics = sorted(directory.glob("metrics_*.jsonl")) if directory.exists() else []
            if metrics:
                started_at = state.get("started_at")
                if started_at and metrics[-1].stat().st_mtime < time.mktime(time.strptime(started_at, "%Y-%m-%d %H:%M:%S")):
                    continue
                lines = metrics[-1].read_text().splitlines()
                if lines:
                    print(task, lines[-1])
    elif args.action == "train-all":
        if args.task or args.dataset or args.resume:
            parser.error("train-all reads all source datasets; use --source for a custom parent or train for a single dataset")
        output = args.output or ROOT / f"outputs/{args.policy}_data1126"
        queue = {"state": "running", "policy": args.policy, "pid": os.getpid(),
                 "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "target_steps": args.steps, "tasks": {}}
        for task in TASKS:
            args.dataset, args.output = task_dataset(task, args.source), output / task
            args.resume = None
            latest = args.output / "checkpoints/latest.json"
            if latest.is_file():
                pointer = read_json(latest)
                if int(pointer["checkpoint"]) >= args.steps:
                    queue["tasks"][task] = {"state": "completed", "output": str(args.output)}
                    continue
                args.resume = latest
            queue["tasks"][task] = {"state": "running", "output": str(args.output)}
            write_json(ROOT / f"reports/train_queue_{args.policy}.json", queue)
            try:
                run_training(args, extra)
            except BaseException:
                queue["state"] = "interrupted"
                queue["tasks"][task]["state"] = "interrupted"
                write_json(ROOT / f"reports/train_queue_{args.policy}.json", queue)
                raise
            queue["tasks"][task]["state"] = "completed"
        queue["state"] = "completed"
        write_json(ROOT / f"reports/train_queue_{args.policy}.json", queue)
    else:
        if not args.task and not args.resume:
            parser.error(f"train requires --task {'|'.join(TASKS)} or --resume")
        args.dataset = args.dataset or task_dataset(args.task or "bin", args.source)
        args.output = args.output or ROOT / f"outputs/{args.policy}_data1126" / (args.task or "resume")
        run_training(args, extra)


if __name__ == "__main__":
    main()
