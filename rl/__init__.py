"""Stage 2 PPO ablation ladder (docs/SPEC_03_RL_TRAINING.md). This package imports nothing.

Run the Stage 2 tests in their own process, separate from the frozen suite::

    python -B -m pytest -v -p no:cacheprovider -o python_files='check_*.py' rl/tests
"""
