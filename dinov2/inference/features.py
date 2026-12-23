"""Deterministic feature extraction with lazy loading of the existing model."""

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import os

import numpy as np
from PIL import Image


DEFAULT_MODEL = 'KevinCha/dinov2-vit-small-remote-sensing'


@dataclass(frozen=True)
class ModelSettings:
    model_path: str = DEFAULT_MODEL
    device: str = 'auto'
    backbone: str = 'student'
    revision: str | None = None
    local_files_only: bool = False

    def __post_init__(self):
        if self.backbone not in ('student', 'teacher'):
            raise ValueError('backbone must be student or teacher')


@dataclass
class PatchFeatures:
    features: np.ndarray
    image: Image.Image
    original_size: tuple[int, int]
    grid: tuple[int, int]  # rows, columns


class FeatureExtractor:
    def __init__(self, settings: ModelSettings):
        self.settings = settings
        self._backbone = None
        self._config = None
        self._device = None

    @property
    def loaded(self):
        return self._backbone is not None

    def status(self):
        packages = {}
        for name in ('torch', 'torchvision', 'transformers', 'timm', 'numpy', 'Pillow', 'scikit-learn', 'mcp'):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        return {'settings': asdict(self.settings), 'model_loaded': self.loaded,
                'active_device': str(self._device) if self.loaded else None, 'packages': packages}

    def _load(self):
        if self.loaded:
            return
        import torch

        device = self.settings.device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else (
                'mps' if torch.backends.mps.is_available() else 'cpu'
            )
        selected = torch.device(device)
        if selected.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable; use --device cpu or an NVIDIA GPU host')
        if selected.type == 'mps' and not torch.backends.mps.is_available():
            raise ValueError('MPS is unavailable; use --device cpu')
        if selected.type not in ('cpu', 'cuda', 'mps'):
            raise ValueError('device must be auto, cpu, cuda[:index], or mps')
        if selected.type != 'cuda':
            os.environ['XFORMERS_DISABLED'] = '1'

        from dinov2.models import DINOv2

        model = DINOv2.from_pretrained(
            self.settings.model_path,
            revision=self.settings.revision,
            local_files_only=self.settings.local_files_only,
            use_safetensors=True,
            torch_dtype=torch.float32,
        )
        self._config = model.config
        self._device = selected
        self._backbone = getattr(model, self.settings.backbone)['backbone'].eval().to(selected)
        self._backbone.requires_grad_(False)
        # Only retain the selected backbone, rather than both models and their heads.
        del model

    @property
    def metadata(self):
        self._load()
        path = Path(self.settings.model_path).expanduser()
        return {
            'model_path': str(path.resolve()) if path.exists() else self.settings.model_path,
            'revision': getattr(self._config, '_commit_hash', None) or self.settings.revision,
            'backbone': self.settings.backbone,
            'image_size': self._config.img_size,
            'patch_size': self._config.patch_size,
            'preprocessing': 'rgb-bilinear-square-imagenet-v1',
        }

    def _tensor(self, image):
        import torch

        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
        tensor = torch.from_numpy(pixels)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        return (tensor - mean) / std

    def encode(self, paths: list[str], batch_size: int = 32):
        if not paths:
            raise ValueError('At least one image is required')
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self._load()
        import torch

        size = self._config.img_size
        features = []
        with torch.inference_mode():
            for offset in range(0, len(paths), batch_size):
                batch = []
                for path in paths[offset:offset + batch_size]:
                    with Image.open(path) as source:
                        image = source.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
                    batch.append(self._tensor(image))
                output = self._backbone(torch.stack(batch).to(self._device))
                features.append(output.x_norm_clstoken.float().cpu().numpy())
        return np.concatenate(features)

    def patches(self, path: str, image_size: int | None = None):
        self._load()
        import torch

        size = image_size if image_size is not None else self._config.img_size
        patch = self._config.patch_size
        if size < patch or size > 1024 or size % patch:
            raise ValueError(f'image_size must be a multiple of patch_size={patch}, at most 1024')
        with Image.open(path) as source:
            original_size = source.size
            image = source.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
        with torch.inference_mode():
            output = self._backbone(self._tensor(image).unsqueeze(0).to(self._device))
        return PatchFeatures(
            features=output.x_norm_patchtokens[0].float().cpu().numpy(),
            image=image,
            original_size=original_size,
            grid=(size // patch, size // patch),
        )
