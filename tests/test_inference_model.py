import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from dinov2.inference.features import FeatureExtractor, ModelSettings


@pytest.fixture(scope='module')
def tiny_checkpoint(tmp_path_factory):
    os.environ['XFORMERS_DISABLED'] = '1'
    import torch
    from dinov2.models import DINOv2, DINOv2Config

    torch.manual_seed(7)
    config = DINOv2Config(img_size=32, patch_size=8, embed_dim=24, depth=2, num_heads=3,
                          dino_head_n_prototypes=16, head_bottleneck_dim=8,
                          head_hidden_dim=32, num_register_tokens=2, drop_path_rate=0.0)
    model = DINOv2(config)
    path = tmp_path_factory.mktemp('checkpoint')
    model.save_pretrained(path, safe_serialization=True)
    return path


def test_real_backbone_loading_features_and_coordinates(tmp_path, tiny_checkpoint):
    from dinov2.inference.operations import match_image_features

    first = tmp_path / 'a.png'
    second = tmp_path / 'b.png'
    Image.new('RGB', (80, 40), (230, 50, 10)).save(first)
    Image.new('RGB', (40, 80), (10, 50, 230)).save(second)
    extractor = FeatureExtractor(ModelSettings(str(tiny_checkpoint), device='cpu', local_files_only=True))
    assert extractor.status()['model_loaded'] is False
    features = extractor.encode([str(first), str(second)], batch_size=2)
    assert features.shape == (2, 24)
    np.testing.assert_allclose(features, extractor.encode([str(first), str(second)], batch_size=1), atol=1e-5)
    assert extractor.loaded
    assert not extractor._backbone.training
    assert all(not param.requires_grad for param in extractor._backbone.parameters())
    patches = extractor.patches(str(first), image_size=64)
    assert patches.features.shape == (64, 24)
    assert patches.grid == (8, 8)
    assert patches.original_size == (80, 40)
    with pytest.raises(ValueError, match='multiple'):
        extractor.patches(str(first), image_size=35)
    result = match_image_features(extractor, first, second, tmp_path / 'real.png', tmp_path / 'real.json',
                                  min_similarity=-1)
    assert result['match_count'] > 0
    for row in result['matches']:
        assert 0 <= row['point_a'][0] <= 80
        assert 0 <= row['point_a'][1] <= 40
        assert 0 <= row['point_b'][0] <= 40
        assert 0 <= row['point_b'][1] <= 80


def test_cli_uses_actual_local_checkpoint(tmp_path, tiny_checkpoint):
    root = tmp_path / 'images'
    root.mkdir()
    for name, color in [('a.png', (255, 0, 0)), ('b.png', (0, 255, 0))]:
        Image.new('RGB', (24, 24), color).save(root / name)
    prefix = [sys.executable, '-m', 'dinov2.inference.cli', '--model-path', str(tiny_checkpoint),
              '--device', 'cpu', '--local-files-only']
    built = subprocess.run(prefix + ['build-index', '--image-dir', str(root),
                                     '--index-path', str(tmp_path / 'cli.npz')],
                           capture_output=True, text=True, check=True, timeout=90)
    assert json.loads(built.stdout)['image_count'] == 2
    searched = subprocess.run(prefix + ['search', '--query-image', str(root / 'a.png'),
                                        '--index-path', str(tmp_path / 'cli.npz')],
                              capture_output=True, text=True, check=True, timeout=90)
    assert Path(json.loads(searched.stdout)['results'][0]['image_path']).name == 'b.png'


def test_stdio_mcp_handshake_without_loading_weights():
    import asyncio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        parameters = StdioServerParameters(command=sys.executable,
                                           args=['-m', 'dinov2.inference.mcp_server'])
        async with stdio_client(parameters) as (reader, writer):
            async with ClientSession(reader, writer) as client:
                await client.initialize()
                assert len((await client.list_tools()).tools) == 5
                result = await client.call_tool('dinov2_status', {})
                assert not result.isError
                assert result.structuredContent['model_loaded'] is False

    asyncio.run(run())
