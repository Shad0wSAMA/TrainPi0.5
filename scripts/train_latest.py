"""Run LeRobot training and retain the latest completed local checkpoint."""

import re
import shutil
from pathlib import Path


def prune_old_checkpoints(latest: Path) -> None:
    for candidate in latest.parent.iterdir():
        if (
            re.fullmatch(r"[0-9]{6,}", candidate.name)
            and int(candidate.name) < int(latest.name)
            and candidate.is_dir()
            and not candidate.is_symlink()
        ):
            shutil.rmtree(candidate)


def main() -> None:
    from lerobot.scripts import lerobot_train

    update_last_checkpoint = lerobot_train.update_last_checkpoint

    def update_last_and_prune(checkpoint_dir: Path) -> None:
        update_last_checkpoint(checkpoint_dir)
        prune_old_checkpoints(checkpoint_dir)

    lerobot_train.update_last_checkpoint = update_last_and_prune
    try:
        lerobot_train.main()
    finally:
        lerobot_train.update_last_checkpoint = update_last_checkpoint


if __name__ == "__main__":
    main()
