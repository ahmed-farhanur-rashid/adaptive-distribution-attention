from dataclasses import dataclass


@dataclass(frozen=True)
class ADAConfig:
    block_size: int = 64
    radius: int = 1
    compressor: str = "soft2"
    rope: bool = True
    calibration: bool = True
    standardize: bool = True
    variance_eps: float = 1e-5
    assignment_eps: float = 1e-4
    gamma_clip: float | None = None
    window: int = 512
    tile_size: int = 128
    distance_clip: int = 0  # optional summary-only signed relative block bias

    factorized_scores: bool = False
    adaptive_threshold: bool = False
    factorized_fp32: bool = False

    def __post_init__(self):
        if self.compressor not in ("mean1", "half2", "soft2", "quadrature2"):
            raise ValueError("unknown compressor")
        if min(self.block_size, self.window, self.tile_size) < 1 or min(self.radius, self.distance_clip) < 0:
            raise ValueError("invalid attention geometry")
        if not 0 < self.assignment_eps < 0.5 or self.variance_eps <= 0:
            raise ValueError("invalid pooling epsilon")
        if self.compressor == "half2" and self.block_size % 2:
            raise ValueError("half2 requires an even block size")
        if self.factorized_fp32 and not self.factorized_scores:
            raise ValueError("factorized_fp32 requires factorized_scores")
        if self.adaptive_threshold and self.compressor != "soft2":
            raise ValueError("adaptive_threshold requires soft2")
        if self.factorized_scores and self.distance_clip:
            raise ValueError("factorized scores support region bias only; use the original backend for distance bias")
        if self.gamma_clip is not None and self.gamma_clip <= 0:
            raise ValueError("gamma_clip must be positive")

    @property
    def slots(self):
        return 1 if self.compressor == "mean1" else 2


def layer_schedule(kind: str, depth: int) -> tuple[str, ...]:
    """Use one-based layer numbering. A hybrid global layer occurs at 3, 6, ..."""
    if depth < 1 or kind not in {"full", "swa", "block_local", "ada", "hybrid", "hybrid_ada"}:
        raise ValueError("invalid schedule or depth")
    if kind == "hybrid":
        return tuple("full" if i % 3 == 0 else "swa" for i in range(1, depth + 1))
    if kind == "hybrid_ada":
        return tuple("full" if i == depth or i % 8 == 0 else "ada" for i in range(1, depth + 1))
    return (kind,) * depth
