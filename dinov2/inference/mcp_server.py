"""MCP interface; the feature model is loaded only when inference is requested."""

import argparse
import logging
import threading
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .cli import add_model_arguments, settings_from_args
from .features import FeatureExtractor, ModelSettings
from . import operations


def create_server(settings=None, *, extractor=None, host='127.0.0.1', port=8000):
    extractor = extractor if extractor is not None else FeatureExtractor(settings or ModelSettings())
    lock = threading.RLock()
    server = FastMCP(
        'dinov2-remote-sensing', host=host, port=port, stateless_http=True, json_response=True,
        instructions='Local RGB remote-sensing image retrieval, frozen-feature classification evaluation, '
                     'and patch matching. Paths refer to files on this server. Outputs never replace '
                     'existing files. Call dinov2_status to inspect the selected model before inference.',
    )
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    model_read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)

    @server.tool(annotations=read, structured_output=True)
    def dinov2_status() -> dict[str, Any]:
        """Inspect model settings and installed dependencies without downloading/loading weights."""
        with lock:
            return extractor.status()

    @server.tool(annotations=write, structured_output=True)
    def build_image_index(image_dir: str, index_path: str, recursive: bool = True,
                          batch_size: int = 32, metric: str = 'l2') -> dict[str, Any]:
        """Encode a local image directory into a new .npz index. Metric: l2 or cosine.

        Supported images: JPG, PNG, TIFF, BMP, WebP (converted to RGB). First inference
        can download model weights unless local-files-only is enabled. Return index metadata.
        """
        with lock:
            return operations.build_image_index(extractor, image_dir, index_path, recursive, batch_size, metric)

    @server.tool(annotations=model_read, structured_output=True)
    def search_similar_images(query_image: str, index_path: str, top_k: int = 10,
                              exclude_self: bool = True) -> dict[str, Any]:
        """Search a saved index with the same model/backbone/revision; return ranked paths and distances.

        Lower squared L2 distance is better; higher cosine similarity is better. top_k is
        capped at the available images. The query path itself is excluded by default.
        First inference can download model weights unless local-files-only is enabled.
        """
        with lock:
            return operations.search_similar_images(extractor, query_image, index_path, top_k, exclude_self)

    @server.tool(annotations=write, structured_output=True)
    def evaluate_scene_classification(data_root: str, train_text: str, test_text: str,
                                      report_path: str, method: str = 'both', k: int = 20,
                                      batch_size: int = 32, metric: str = 'l2') -> dict[str, Any]:
        """Evaluate disjoint labeled splits with knn, linear, or both; save a new .json report.

        Split files are headerless CSV: image_path,integer_label; paths are relative to
        data_root or absolute. Freeze the backbone; fit only a logistic regression for
        linear probing. Return accuracy percentages and macro F1. Full predictions and
        confusion matrices are saved in report_path. k is capped at the train split size.
        """
        with lock:
            return operations.evaluate_scene_classification(
                extractor, data_root, train_text, test_text, report_path, method, k, batch_size, metric
            )

    @server.tool(annotations=write, structured_output=True)
    def match_image_features(image_a: str, image_b: str, output_image: str, report_path: str,
                             image_size: int | None = None, max_matches: int = 50,
                             min_similarity: float = 0.6, mutual: bool = True) -> dict[str, Any]:
        """Match patch features between two RGB images; save a new .png preview and .json report.

        Return patch-center coordinates in ORIGINAL image pixels (x right, y down).
        image_size defaults to the model size; otherwise use a patch-size multiple <=1024.
        Use cosine similarity and optionally mutual nearest neighbors. These are semantic
        candidate correspondences; geometric registration has not been verified.
        """
        with lock:
            return operations.match_image_features(
                extractor, image_a, image_b, output_image, report_path,
                image_size, max_matches, min_similarity, mutual
            )

    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description='DINOv2 remote-sensing MCP server')
    add_model_arguments(parser)
    parser.add_argument('--transport', choices=['stdio', 'streamable-http'], default='stdio')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    create_server(settings_from_args(args), host=args.host, port=args.port).run(transport=args.transport)


if __name__ == '__main__':
    main()
