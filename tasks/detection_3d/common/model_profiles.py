"""Lazy, explicit profiles for the additional four-camera detectors."""

from dataclasses import asdict, dataclass
from pathlib import Path

from .schema import HistoryPolicy


@dataclass(frozen=True)
class ModelProfile:
    name: str
    offsets_us: tuple[int, ...]
    source: str
    revision: str
    upstream_directory: str
    config: str
    supervision: str = "current 3D boxes"
    gradient_clip: float = 35.0

    def policy(self) -> HistoryPolicy:
        return HistoryPolicy(self.offsets_us)

    def root(self) -> Path:
        return Path(__file__).resolve().parents[1] / self.upstream_directory

    def contract(self) -> dict:
        value = asdict(self)
        value.update(recipe="geniedrive-fourcam-r50-v1", backbone="ImageNet ResNet50",
                     source_image_wh=[1280, 704], resize_wh=[800, 440], padded_wh=[800, 448],
                     history_labels=False, evaluation="independent causal fixed windows",
                     input_normalization="RGB ImageNet mean/std; padding after normalization",
                     augmentation="fixed image geometry; GridMask where enabled by native model",
                     training_budget=200_000, precision="fp32", runtime_qualified=False)
        # JSON round-trip stability is required by full-state resume.
        value["offsets_us"] = list(self.offsets_us)
        return value


PROFILES = {
    "bevheight_plus": ModelProfile(
        "bevheight_plus", tuple(range(-4_000_000, 1, 500_000)), "https://github.com/yanglei18/BEVHeight_Plus",
        "32c67433f8facca6ea3976cfc03c14f9932ed9a2", "bevheight_plus/upstream",
        "nuscense_bevheight_plus/configs/bevheight_plus/bevheight_plus-r50-depth-cbgs.py",
        "current 3D boxes, current LiDAR depth and signed height; unlabelled causal history", gradient_clip=5.),
    "bevheight": ModelProfile(
        "bevheight", (0,), "https://github.com/ADLab-AutoDrive/BEVHeight",
        "dfc9cba0769d04461d45dfd985469a5c1433faf0", "bevheight/upstream",
        "exps/dair-v2x/bev_height_lss_r50_864_1536_128x128_102.py",
        "current 3D boxes; native height-only lifting, no added dense height loss"),
    "polarformer": ModelProfile(
        "polarformer", (0,), "https://github.com/fudan-zvg/PolarFormer",
        "dadd1bfd213e00ddf3e6c77c4733acc089131142", "polarformer/upstream",
        "projects/configs/polarformer/polarformer_r101.py"),
    "sparsebev": ModelProfile(
        "sparsebev", tuple(range(-3_500_000, 1, 500_000)), "https://github.com/MCG-NJU/SparseBEV",
        "024778a5fb4eb98a1b72dd6e2e16b054fea87c94", "sparsebev/upstream",
        "configs/r50_nuimg_704x256.py"),
    "streampetr": ModelProfile(
        "streampetr", (-500_000, -100_000, 0), "https://github.com/exiawsh/StreamPETR",
        "95f64702306ccdb7a78889578b2a55b5deb35b2a", "streampetr/upstream",
        "projects/configs/StreamPETR/stream_petr_r50_flash_704_bs1_8key_2grad_24e.py",
        "current 3D boxes and projected current 2D boxes/centres/depth; history memory only"),
    "bevdet4d": ModelProfile(
        "bevdet4d", (-500_000, 0), "https://github.com/HuangJunJie2017/BEVDet",
        "26144be7c11c2972a8930d6ddd6471b8ea900d13", "bevdet4d/upstream",
        "configs/bevdet/bevdet-r50-4d-cbgs.py", gradient_clip=5.0),
    "bevformer_v2": ModelProfile(
        "bevformer_v2", (-500_000, 0), "https://github.com/fundamentalvision/BEVFormer",
        "66b65f3a1f58caf0507cb2a971b9c0e7f842376c", "bevformer/upstream",
        "projects/configs/bevformerv2/bevformerv2-r50-t2-24ep.py",
        "current 3D boxes plus current DD3D perspective supervision; missing attributes masked"),
}


def profile(name: str) -> ModelProfile:
    try:
        return PROFILES[name]
    except KeyError as error:
        raise ValueError(f"Unknown additional detector: {name}") from error
