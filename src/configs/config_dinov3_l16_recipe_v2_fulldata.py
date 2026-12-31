"""Recipe v2 candidate: the published L/16 recipe plus three switches.

Everything else matches config_dinov3_l16_fromscratch_fulldata.py. Test the
switches one at a time on S/16 before spending an L/16 run on this; the plan
and the rollback steps are in TODO_TRAINING.md.
"""

from src.config import TrainConfig

config = TrainConfig(
    model_name="vit_large_patch16_dinov3.lvd1689m",
    per_tag_head=True,
    adam_eps=1e-10,
    decay_norm_bias=False,
)
