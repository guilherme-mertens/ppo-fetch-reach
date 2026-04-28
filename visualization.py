import json
from datetime import datetime
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def create_tb_writer(train_config: dict, env_config: dict) -> tuple[SummaryWriter, str]:
    """
    Create a TensorBoard SummaryWriter and return it alongside the run ID (timestamp).
    Runs are stored under runs/<experiment_name>/<run_id> so TensorBoard can compare
    multiple experiments by launching: tensorboard --logdir runs
    """
    run_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path("runs") / train_config["experiment_name"] / run_id
    writer  = SummaryWriter(log_dir=str(log_dir))
    writer.add_text("config/train", f"```json\n{json.dumps(train_config, indent=2)}\n```", 0)
    writer.add_text("config/env",   f"```json\n{json.dumps(env_config,   indent=2)}\n```", 0)
    return writer, run_id


def log_train_metrics(writer: SummaryWriter, metrics: dict, step: int):
    for name, value in metrics.items():
        writer.add_scalar(f"train/{name}", value, step)


def log_eval_metrics(writer: SummaryWriter, metrics: dict, step: int):
    for name, value in metrics.items():
        writer.add_scalar(f"eval/{name}", value, step)
