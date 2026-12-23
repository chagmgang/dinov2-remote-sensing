"""Image retrieval, scene classification evaluation, and patch correspondences."""

import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}


def image_path(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'Image does not exist: {path}')
    return str(path)


def output_path(value, suffix):
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() != suffix:
        raise ValueError(f'Output must have the {suffix} extension: {path}')
    if path.exists():
        raise FileExistsError(f'Output already exists; choose a new path: {path}')
    return path


def _write_artifact(path, writer):
    """Publish a complete file without replacing an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            writer(temporary)
            temporary.flush()
            os.link(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _write_json(path, value):
    _write_artifact(path, lambda stream: stream.write(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    ))


def _features(value):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 2 or not all(value.shape) or not np.isfinite(value).all():
        raise ValueError('Features must be a nonempty finite two-dimensional array')
    return value


def _normalize(value):
    norms = np.linalg.norm(value, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError('Cosine similarity requires nonzero feature vectors')
    return value / norms


def nearest_neighbors(query, reference, k, metric='l2'):
    """Exact neighbors with bounded distance-matrix memory and stable ties.

    Returns squared L2 distance, or cosine distance (1 - similarity).
    """
    query, reference = _features(query), _features(reference)
    if query.shape[1] != reference.shape[1]:
        raise ValueError('Query and reference feature dimensions differ')
    if k < 1:
        raise ValueError('k must be positive')
    if metric not in ('l2', 'cosine'):
        raise ValueError('metric must be l2 or cosine')
    k = min(k, len(reference))
    if metric == 'cosine':
        query, reference = _normalize(query), _normalize(reference)
    all_distances, all_indices = [], []
    for start in range(0, len(query), 128):
        q = query[start:start + 128]
        best_distances = np.empty((len(q), 0), dtype=np.float32)
        best_indices = np.empty((len(q), 0), dtype=np.int64)
        for offset in range(0, len(reference), 4096):
            r = reference[offset:offset + 4096]
            similarities = q @ r.T
            if metric == 'cosine':
                distances = 1.0 - np.clip(similarities, -1.0, 1.0)
            else:
                distances = np.maximum(
                    (q * q).sum(1)[:, None] + (r * r).sum(1)[None, :] - 2 * similarities,
                    0.0,
                )
            indices = np.broadcast_to(np.arange(offset, offset + len(r)), distances.shape)
            candidates = np.concatenate((best_distances, distances), axis=1)
            candidate_indices = np.concatenate((best_indices, indices), axis=1)
            order = np.argsort(candidates, axis=1, kind='stable')[:, :k]
            best_distances = np.take_along_axis(candidates, order, axis=1)
            best_indices = np.take_along_axis(candidate_indices, order, axis=1)
        all_distances.append(best_distances)
        all_indices.append(best_indices)
    return np.concatenate(all_distances), np.concatenate(all_indices)


def build_image_index(extractor, image_dir, index_path, recursive=True,
                      batch_size=32, metric='l2'):
    destination = output_path(index_path, '.npz')
    if metric not in ('l2', 'cosine'):
        raise ValueError('metric must be l2 or cosine')
    root = Path(image_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'Image directory does not exist: {root}')
    candidates = root.rglob('*') if recursive else root.glob('*')
    paths = sorted({str(path.resolve()) for path in candidates
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS})
    if not paths:
        raise ValueError(f'No supported images found in {root}')
    features = _features(extractor.encode(paths, batch_size))
    if len(features) != len(paths):
        raise ValueError('Feature count differs from image count')
    if metric == 'cosine':
        _normalize(features)
    metadata = {'format_version': 1, 'feature_model': extractor.metadata, 'metric': metric}
    _write_artifact(destination, lambda stream: np.savez(
        stream, features=features, paths=np.asarray(paths), metadata=json.dumps(metadata)
    ))
    return {'index_path': str(destination), 'image_count': len(paths),
            'feature_dimension': features.shape[1], **metadata}


def search_similar_images(extractor, query_image, index_path, top_k=10, exclude_self=True):
    if top_k < 1:
        raise ValueError('top_k must be positive')
    query_path = image_path(query_image)
    with np.load(Path(index_path).expanduser(), allow_pickle=False) as archive:
        features = _features(archive['features'])
        paths = archive['paths'].tolist()
        metadata = json.loads(str(archive['metadata'].item()))
    if metadata.get('format_version') != 1 or len(paths) != len(features):
        raise ValueError('Invalid or unsupported index format')
    if metadata['feature_model'] != extractor.metadata:
        raise ValueError('Index model/backbone/revision/preprocessing differ; use the same settings or rebuild')
    if exclude_self:
        keep = np.asarray([str(Path(p).resolve()) != query_path for p in paths])
        features = features[keep]
        paths = [path for path, include in zip(paths, keep) if include]
    if not paths:
        return {'query_image': query_path, 'metric': metadata['metric'], 'results': []}
    query = extractor.encode([query_path], batch_size=1)
    distances, indices = nearest_neighbors(query, features, top_k, metadata['metric'])
    results = []
    for rank, (distance, index) in enumerate(zip(distances[0], indices[0]), 1):
        result = {'rank': rank, 'image_path': paths[int(index)]}
        if metadata['metric'] == 'cosine':
            result['cosine_similarity'] = float(1.0 - distance)
        else:
            result['squared_l2_distance'] = float(distance)
        results.append(result)
    return {'query_image': query_path, 'metric': metadata['metric'], 'results': results}


def read_labeled_images(filename, data_root):
    root = Path(data_root).expanduser().resolve()
    paths, labels = [], []
    with Path(filename).expanduser().open(newline='', encoding='utf-8') as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row or not any(cell.strip() for cell in row):
                continue
            if len(row) != 2:
                raise ValueError(f'{filename}:{line}: expected image_path,integer_label (no header)')
            try:
                label = int(row[1].strip())
            except ValueError as error:
                raise ValueError(f'{filename}:{line}: label must be an integer') from error
            paths.append(image_path(root / row[0].strip()))
            labels.append(label)
    if not paths:
        raise ValueError(f'No labeled images found: {filename}')
    if len(set(paths)) != len(paths):
        raise ValueError(f'Duplicate images in split: {filename}')
    return paths, np.asarray(labels)


def evaluate_scene_classification(extractor, data_root, train_text, test_text, report_path,
                                  method='both', k=20, batch_size=32, metric='l2'):
    destination = output_path(report_path, '.json')
    if method not in ('knn', 'linear', 'both'):
        raise ValueError('method must be knn, linear, or both')
    if k < 1:
        raise ValueError('k must be positive')
    if metric not in ('l2', 'cosine'):
        raise ValueError('metric must be l2 or cosine')
    train_paths, train_labels = read_labeled_images(train_text, data_root)
    test_paths, test_labels = read_labeled_images(test_text, data_root)
    overlap = set(train_paths) & set(test_paths)
    if overlap:
        raise ValueError(f'Train/test images overlap ({len(overlap)}); use disjoint splits')
    if method in ('linear', 'both') and len(np.unique(train_labels)) < 2:
        raise ValueError('Linear probing requires at least two training classes')
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    train_features = _features(extractor.encode(train_paths, batch_size))
    test_features = _features(extractor.encode(test_paths, batch_size))
    predictions = {}
    effective_k = min(k, len(train_paths))
    if method in ('knn', 'both'):
        _, indices = nearest_neighbors(test_features, train_features, effective_k, metric)
        votes = train_labels[indices]
        predicted = []
        for vote in votes:
            classes, counts = np.unique(vote, return_counts=True)
            predicted.append(classes[counts.argmax()])
        predictions['knn'] = np.asarray(predicted)
    if method in ('linear', 'both'):
        from sklearn.linear_model import LogisticRegression

        classifier = LogisticRegression(random_state=0, C=0.316, max_iter=1000)
        classifier.fit(train_features, train_labels)
        predictions['linear'] = classifier.predict(test_features)
    labels = sorted(set(train_labels.tolist()) | set(test_labels.tolist()))
    metrics, summaries = {}, {}
    for name, predicted in predictions.items():
        classification = classification_report(test_labels, predicted, labels=labels,
                                               output_dict=True, zero_division=0)
        summary = {'accuracy_percent': float(accuracy_score(test_labels, predicted) * 100),
                   'macro_f1': float(classification['macro avg']['f1-score'])}
        if name == 'knn':
            summary.update({'requested_k': k, 'effective_k': effective_k, 'metric': metric})
        summaries[name] = summary
        metrics[name] = {**summary, 'classification_report': classification,
                         'confusion_matrix': confusion_matrix(test_labels, predicted, labels=labels).tolist(),
                         'predictions': [{'image_path': path, 'label': int(label), 'prediction': int(pred)}
                                         for path, label, pred in zip(test_paths, test_labels, predicted)]}
    result = {'report_path': str(destination), 'feature_model': extractor.metadata,
              'train_count': len(train_paths), 'test_count': len(test_paths),
              'labels': labels, 'metrics': metrics}
    _write_json(destination, result)
    return {**result, 'metrics': summaries}


def match_image_features(extractor, image_a, image_b, output_image, report_path,
                         image_size=None, max_matches=50, min_similarity=0.6, mutual=True):
    preview_path = output_path(output_image, '.png')
    destination = output_path(report_path, '.json')
    if not 1 <= max_matches <= 500:
        raise ValueError('max_matches must be between 1 and 500')
    if not -1.0 <= min_similarity <= 1.0:
        raise ValueError('min_similarity must be between -1 and 1')
    paths = [image_path(image_a), image_path(image_b)]
    a, b = [extractor.patches(path, image_size) for path in paths]
    for item in (a, b):
        if item.grid[0] * item.grid[1] != len(item.features):
            raise ValueError('Patch feature count differs from the spatial grid')
    distances, indices = nearest_neighbors(a.features, b.features, 1, 'cosine')
    scores, targets = 1.0 - distances[:, 0], indices[:, 0]
    keep = scores >= min_similarity
    if mutual:
        _, reverse = nearest_neighbors(b.features, a.features, 1, 'cosine')
        keep &= reverse[targets, 0] == np.arange(len(a.features))
    sources = np.flatnonzero(keep)
    sources = sources[np.argsort(-scores[sources], kind='stable')[:max_matches]]

    def center(index, grid, size):
        rows, columns = grid
        return [float((index % columns + 0.5) * size[0] / columns),
                float((index // columns + 0.5) * size[1] / rows)]

    canvas = Image.new('RGB', (a.image.width + b.image.width, max(a.image.height, b.image.height)))
    canvas.paste(a.image, (0, 0))
    canvas.paste(b.image, (a.image.width, 0))
    draw = ImageDraw.Draw(canvas)
    palette = [(0, 160, 215), (220, 55, 60), (245, 180, 0), (40, 150, 100), (135, 75, 145)]
    matches = []
    for rank, source in enumerate(sources):
        target = int(targets[source])
        p1 = center(int(source), a.grid, a.image.size)
        p2 = center(target, b.grid, b.image.size)
        shifted = [p2[0] + a.image.width, p2[1]]
        color = palette[rank % len(palette)]
        draw.line((*p1, *shifted), fill=color, width=2)
        for x, y in (p1, shifted):
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        matches.append({'patch_a': int(source), 'patch_b': target,
                        'point_a': center(int(source), a.grid, a.original_size),
                        'point_b': center(target, b.grid, b.original_size),
                        'cosine_similarity': float(scores[source])})
    result = {'image_a': paths[0], 'image_b': paths[1],
              'output_image': str(preview_path), 'report_path': str(destination),
              'feature_model': extractor.metadata, 'original_size_a': list(a.original_size),
              'original_size_b': list(b.original_size), 'grid_a': list(a.grid), 'grid_b': list(b.grid),
              'coordinate_system': 'original image pixels, x right / y down, patch centers',
              'method': 'cosine mutual nearest neighbors' if mutual else 'cosine nearest neighbors',
              'min_similarity': min_similarity, 'match_count': len(matches), 'matches': matches}
    _write_artifact(preview_path, lambda stream: canvas.save(stream, format='PNG'))
    _write_json(destination, result)
    return result
