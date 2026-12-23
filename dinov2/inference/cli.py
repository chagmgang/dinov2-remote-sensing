"""JSON CLI shared by humans, skills, and automation."""

import argparse
import json
import os
from .features import DEFAULT_MODEL, FeatureExtractor, ModelSettings
from . import operations


def add_model_arguments(parser):
    parser.add_argument('--model-path', default=os.environ.get('DINOV2_RS_MODEL', DEFAULT_MODEL))
    parser.add_argument('--device', default=os.environ.get('DINOV2_RS_DEVICE', 'auto'))
    parser.add_argument('--backbone', choices=['student', 'teacher'],
                        default=os.environ.get('DINOV2_RS_BACKBONE', 'student'))
    parser.add_argument('--revision', default=os.environ.get('DINOV2_RS_REVISION'))
    parser.add_argument('--local-files-only', action='store_true',
                        default=os.environ.get('DINOV2_RS_LOCAL_FILES_ONLY', '').lower() in ('1', 'true', 'yes'))


def settings_from_args(args):
    return ModelSettings(model_path=args.model_path, device=args.device, backbone=args.backbone,
                         revision=args.revision, local_files_only=args.local_files_only)


def build_parser():
    parser = argparse.ArgumentParser(description='DINOv2 remote-sensing inference; returns JSON')
    add_model_arguments(parser)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status', help='Show settings and dependencies without loading weights')

    build = commands.add_parser('build-index', help='Encode images into a reusable NPZ index')
    build.add_argument('--image-dir', required=True)
    build.add_argument('--index-path', required=True)
    build.add_argument('--no-recursive', action='store_true')
    build.add_argument('--batch-size', type=int, default=32)
    build.add_argument('--metric', choices=['l2', 'cosine'], default='l2')

    search = commands.add_parser('search', help='Find nearest images in a saved index')
    search.add_argument('--query-image', required=True)
    search.add_argument('--index-path', required=True)
    search.add_argument('--top-k', type=int, default=10)
    search.add_argument('--include-self', action='store_true')

    evaluate = commands.add_parser('evaluate', help='Evaluate frozen features with kNN and/or linear probing')
    evaluate.add_argument('--data-root', required=True)
    evaluate.add_argument('--train-text', required=True)
    evaluate.add_argument('--test-text', required=True)
    evaluate.add_argument('--report-path', required=True)
    evaluate.add_argument('--method', choices=['knn', 'linear', 'both'], default='both')
    evaluate.add_argument('--k', type=int, default=20)
    evaluate.add_argument('--batch-size', type=int, default=32)
    evaluate.add_argument('--metric', choices=['l2', 'cosine'], default='l2')

    match = commands.add_parser('match', help='Match patch centers and save a PNG and JSON report')
    match.add_argument('--image-a', required=True)
    match.add_argument('--image-b', required=True)
    match.add_argument('--output-image', required=True)
    match.add_argument('--report-path', required=True)
    match.add_argument('--image-size', type=int)
    match.add_argument('--max-matches', type=int, default=50)
    match.add_argument('--min-similarity', type=float, default=0.6)
    match.add_argument('--one-way', action='store_true')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        extractor = FeatureExtractor(settings_from_args(args))
        parameters = vars(args).copy()
        for name in ('model_path', 'device', 'backbone', 'revision', 'local_files_only', 'command'):
            parameters.pop(name)
        if args.command == 'status':
            result = extractor.status()
        else:
            if args.command == 'build-index':
                parameters['recursive'] = not parameters.pop('no_recursive')
                operation = operations.build_image_index
            elif args.command == 'search':
                parameters['exclude_self'] = not parameters.pop('include_self')
                operation = operations.search_similar_images
            elif args.command == 'evaluate':
                operation = operations.evaluate_scene_classification
            else:
                parameters['mutual'] = not parameters.pop('one_way')
                operation = operations.match_image_features
            result = operation(extractor, **parameters)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except Exception as error:
        parser.exit(2, f'{type(error).__name__}: {error}\n')


if __name__ == '__main__':
    main()
