from dataclasses import asdict, dataclass
from pathlib import Path

@dataclass
class TrainConfig:
    image_size: int = 448
    batch_size: int = 48
    epochs: int = 20
    learning_rate: float = 2e-4
    weight_decay: float = 0.05
    num_workers: int = 8
    seed: int = 42
    warmup_epochs: int = 2
    model_name: str = "vit_large_patch16_dinov3.lvd1689m"
    train_parquet: Path = Path("data/danbooru2025_train.parquet")
    val_parquet: Path = Path("data/danbooru2025_val.parquet")
    tag_to_id: Path = Path("data/tag_to_id.json")
    checkpoint_dir: Path = Path("checkpoints")
    run_dir: Path = Path("runs")
    threshold: float = 0.5
    prefetch_factor: int = 2
    download_workers: int = 32
    download_retries: int = 3
    save_epochs: int = 1
    backbone_lr_mult: float = 0.1
    head_lr_mult: float = 1.0
    proj_lr_mult: float = 1.0
    ema_decay: float = 0.999
    num_classes: int = 0
    val_interval: int = 1
    compute_multilabel_metrics: bool = True
    # Transfer learning
    checkpoint: str = ""  # transfer source .pt (CLI --checkpoint overrides)
    projector: str = ""  # "in:out" embed dims when head dim != backbone dim; empty = no projector
    # Knowledge distillation
    teacher_path: str = ""  # .pt checkpoint or ONNX dir for logits distillation
    kd_weight: float = 0.5
    kd_loss: str = "sigmoid"  # "sigmoid" (per-tag BCE to teacher probs) or "softmax" (old KL, for reproducing old runs)
    # Recipe v2 switches. Defaults reproduce the published L/16 recipe; see TODO_TRAINING.md.
    per_tag_head: bool = False  # per-tag classifier weight + bias on top of the shared classifier
    adam_eps: float = 1e-8  # gradients are ~1e-8 because BCE averages over ~11k tags; v2 uses 1e-10
    decay_norm_bias: bool = True  # False: no weight decay on norms, biases, tag queries, tokens
    grad_clip: float = 0.0  # max global grad norm; 0 = off

    def projector_dims(self) -> tuple[int, int] | None:
        """Parse `projector` ("in:out") into (in_dim, out_dim), or None."""
        if not self.projector:
            return None
        parts = self.projector.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid projector field: {self.projector!r} (expected 'in:out')")
        return int(parts[0]), int(parts[1])

    def to_dict(self):
        return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(self).items()}
