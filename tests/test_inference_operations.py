import asyncio
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from dinov2.inference.features import PatchFeatures
from dinov2.inference import operations as ops


class ColorExtractor:
    """Small deterministic features so tests have independently known answers."""
    metadata = {'model_path': 'test-colors', 'revision': '1', 'backbone': 'student',
                'image_size': 16, 'patch_size': 8, 'preprocessing': 'test'}

    def encode(self, paths, batch_size=32):
        result = []
        for path in paths:
            with Image.open(path) as image:
                result.append(np.asarray(image.convert('RGB')).mean((0, 1)))
        return np.asarray(result, dtype=np.float32)

    def patches(self, path, image_size=None):
        with Image.open(path) as source:
            size = source.size
            image = source.convert('RGB').resize((16, 16))
        return PatchFeatures(np.eye(4, dtype=np.float32), image, size, (2, 2))

    def status(self):
        return {'model_loaded': False, 'test_backend': True}


@pytest.fixture
def images(tmp_path):
    colors = {'red.png': (255, 0, 0), 'red2.png': (240, 0, 0),
              'green.png': (0, 255, 0), 'green2.png': (0, 240, 0),
              'query.png': (250, 0, 0), 'testgreen.png': (0, 250, 0)}
    root = tmp_path / 'images'
    root.mkdir()
    for name, color in colors.items():
        Image.new('RGB', (80, 40), color).save(root / name)
    return root


@pytest.mark.parametrize('metric', ['l2', 'cosine'])
def test_neighbors_agree_with_brute_force(metric):
    rng = np.random.default_rng(17)
    q = rng.normal(size=(130, 7)).astype(np.float32)
    r = rng.normal(size=(4100, 7)).astype(np.float32)
    if metric == 'cosine':
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        brute = 1 - q @ r.T
    else:
        brute = ((q[:, None, :] - r[None, :, :]) ** 2).sum(2)
    expected = np.argsort(brute, axis=1, kind='stable')[:, :3]
    distances, indices = ops.nearest_neighbors(q, r, 3, metric)
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_allclose(distances, np.take_along_axis(brute, expected, axis=1), atol=1e-5)


def test_neighbor_ties_and_oversized_k():
    distances, indices = ops.nearest_neighbors([[1, 0]], [[1, 0], [1, 0]], 20)
    assert indices.tolist() == [[0, 1]]
    assert distances.tolist() == [[0, 0]]
    with pytest.raises(ValueError, match='nonzero'):
        ops.nearest_neighbors([[0, 0]], [[1, 0]], 1, 'cosine')


@pytest.mark.parametrize('metric', ['l2', 'cosine'])
def test_index_roundtrip_excludes_self_and_caps_k(tmp_path, images, metric):
    index = tmp_path / 'index.npz'
    built = ops.build_image_index(ColorExtractor(), images, index, metric=metric)
    assert built['image_count'] == 6
    result = ops.search_similar_images(ColorExtractor(), images / 'query.png', index, top_k=20)
    assert len(result['results']) == 5
    assert str(images / 'query.png') not in [row['image_path'] for row in result['results']]
    assert 'red' in Path(result['results'][0]['image_path']).stem
    with pytest.raises(FileExistsError):
        ops.build_image_index(ColorExtractor(), images, index)
    different = ColorExtractor()
    different.metadata = {**different.metadata, 'backbone': 'teacher'}
    with pytest.raises(ValueError, match='differ'):
        ops.search_similar_images(different, images / 'query.png', index)


def split_files(tmp_path):
    train = tmp_path / 'train.txt'
    test = tmp_path / 'test.txt'
    train.write_text('red.png,-7\nred2.png,-7\ngreen.png,1000000000\ngreen2.png,1000000000\n')
    test.write_text('query.png,-7\ntestgreen.png,1000000000\n')
    return train, test


def test_evaluation_reports_predictions_and_sparse_labels(tmp_path, images):
    train, test = split_files(tmp_path)
    report = tmp_path / 'evaluation.json'
    result = ops.evaluate_scene_classification(ColorExtractor(), images, train, test, report, k=1)
    assert result['metrics']['knn']['accuracy_percent'] == 100.0
    assert result['metrics']['linear']['accuracy_percent'] == 100.0
    full = json.loads(report.read_text())
    assert full['metrics']['knn']['confusion_matrix'] == [[1, 0], [0, 1]]
    assert len(full['metrics']['linear']['predictions']) == 2
    capped = ops.evaluate_scene_classification(ColorExtractor(), images, train, test,
                                               tmp_path / 'capped.json', method='knn', k=20)
    assert capped['metrics']['knn']['effective_k'] == 4


def test_evaluation_rejects_overlap_and_malformed_csv(tmp_path, images):
    train, test = split_files(tmp_path)
    test.write_text('red.png,-7\n')
    with pytest.raises(ValueError, match='overlap'):
        ops.evaluate_scene_classification(ColorExtractor(), images, train, test, tmp_path / 'bad.json')
    test.write_text('query.png,label\n')
    with pytest.raises(ValueError, match='integer'):
        ops.read_labeled_images(test, images)
    test.write_text('query.png,1,unexpected\n')
    with pytest.raises(ValueError, match='expected'):
        ops.read_labeled_images(test, images)


def test_matching_returns_original_pixel_centers(tmp_path, images):
    result = ops.match_image_features(ColorExtractor(), images / 'red.png', images / 'green.png',
                                      tmp_path / 'matches.png', tmp_path / 'matches.json')
    assert result['match_count'] == 4
    assert result['matches'][0]['point_a'] == [20.0, 10.0]
    assert result['matches'][3]['point_b'] == [60.0, 30.0]
    assert all(row['patch_a'] == row['patch_b'] for row in result['matches'])
    with Image.open(result['output_image']) as preview:
        assert preview.size == (32, 16)
    assert json.loads(Path(result['report_path']).read_text())['matches'] == result['matches']


def test_matching_can_return_no_candidates(tmp_path, images):
    class OppositeExtractor(ColorExtractor):
        def patches(self, path, image_size=None):
            item = super().patches(path, image_size)
            if Path(path).name == 'green.png':
                item.features *= -1
            return item
    result = ops.match_image_features(OppositeExtractor(), images / 'red.png', images / 'green.png',
                                      tmp_path / 'empty.png', tmp_path / 'empty.json', min_similarity=0.9)
    assert result['match_count'] == 0


def test_mcp_tools_execute_all_workflows(tmp_path, images):
    from mcp.shared.memory import create_connected_server_and_client_session
    from dinov2.inference.mcp_server import create_server

    train, test = split_files(tmp_path)

    async def run():
        server = create_server(extractor=ColorExtractor())
        async with create_connected_server_and_client_session(server) as client:
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {
                'dinov2_status', 'build_image_index', 'search_similar_images',
                'evaluate_scene_classification', 'match_image_features',
            }
            calls = [
                ('dinov2_status', {}),
                ('build_image_index', {'image_dir': str(images), 'index_path': str(tmp_path / 'mcp.npz')}),
                ('search_similar_images', {'query_image': str(images / 'query.png'),
                                           'index_path': str(tmp_path / 'mcp.npz'), 'top_k': 2}),
                ('evaluate_scene_classification', {'data_root': str(images), 'train_text': str(train),
                                                   'test_text': str(test), 'report_path': str(tmp_path / 'mcp-eval.json'), 'k': 1}),
                ('match_image_features', {'image_a': str(images / 'red.png'), 'image_b': str(images / 'green.png'),
                                          'output_image': str(tmp_path / 'mcp-match.png'),
                                          'report_path': str(tmp_path / 'mcp-match.json')}),
            ]
            for name, arguments in calls:
                result = await client.call_tool(name, arguments)
                assert not result.isError, result.content
                assert result.structuredContent is not None
            invalid = await client.call_tool('search_similar_images', {
                'query_image': str(images / 'query.png'), 'index_path': str(tmp_path / 'mcp.npz'), 'top_k': 0,
            })
            assert invalid.isError

    asyncio.run(run())
