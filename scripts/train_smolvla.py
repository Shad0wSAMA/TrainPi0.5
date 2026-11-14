"""Run SmolVLA training and retain the newest completed local checkpoint.

This deliberately shares the checkpoint-retention wrapper used by PI0.5.  It
only changes the policy selected by the command constructed in ``pipeline``.
"""

from .train_latest import main


if __name__ == "__main__":
    main()
