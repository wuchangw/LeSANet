"""Public LeSANet entry point."""
from models import LeSANet, build_from_checkpoint, make_model

__all__ = ["LeSANet", "build_model", "build_from_checkpoint"]


def build_model(seed=42):
    """Build LeSANet with PMM, SRW, DS, and training-only RPS."""
    return make_model("combined", seed)
