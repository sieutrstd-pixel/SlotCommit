from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    dataset: str
    backbone: str
    slots: int
    dim: int
    resolution: int
    steps: int
    lr: float
    videos: int
    frames: int
    seed: int

    @property
    def ytvis(self):
        return self.dataset == "ytvis"


RECIPES = {
    "movi_c": Recipe("movi_c", "vit_small_patch14_dinov2", 11, 64, 336, 100_000, 4e-4, 250, 6000, 43),
    "movi_e": Recipe("movi_e", "vit_base_patch14_dinov2", 15, 128, 336, 300_000, 4e-4, 250, 6000, 43),
    "ytvis": Recipe("ytvis", "vit_base_patch14_dinov2", 7, 64, 518, 100_000, 8e-4, 210, 7481, 44),
}

POLICIES = ("matched-ssc", "slotcommit")
