---
name: remote-sensing-dinov2
description: Search similar satellite or aerial RGB images, evaluate scene classification with frozen DINOv2 features, or match patch features between two images using the dinov2-remote-sensing project. Use for image examples and labeled image splits.
---

# Remote-sensing DINOv2

Use the project's common inference API through its MCP tools or `dinov2-rs` CLI.
The default checkpoint is `KevinCha/dinov2-vit-small-remote-sensing`, student backbone.
Read [references/usage.md](references/usage.md) for CLI equivalents and model settings.

## Choose the operation

- **Image retrieval:** `build_image_index` once for a directory, then `search_similar_images`
  for each query image. Reuse an existing compatible index. Report ranked image paths
  with their metric and scores. Lower squared L2 distance or higher cosine similarity
  means a closer feature representation.
- **Scene classification evaluation:** `evaluate_scene_classification` with the provided
  train/test lists and data root. Default to `both` for kNN and linear probing. Use existing
  splits; split files are headerless `image_path,integer_label` CSV. Report accuracy in
  percent, macro F1, split sizes, and effective k; link the saved JSON report.
- **Feature matching:** `match_image_features` with two images and new PNG/JSON output
  paths. Default to mutual nearest neighbors. Show the PNG and link the JSON. Coordinates
  in the report are patch centers in each ORIGINAL image, with x right and y down.

## Execution details

1. Call `dinov2_status` (or `dinov2-rs status`) to inspect configured settings. Listing
   tools and status do not load weights. First inference may download weights; offline
   runs require a cached/local checkpoint and `--local-files-only`.
2. Input and output paths belong to the machine running the MCP server. A local client
   path is not automatically available on a remote inference host.
3. Use the same checkpoint, revision, backbone, and preprocessing to build and search
   an index. A mismatch raises an error; choose the matching settings or build a new index.
4. Outputs require new `.npz`, `.json`, or `.png` paths and never replace existing files.
   Use task-specific output names. Return artifact paths even when there are zero matches.
5. Reduce batch size if inference runs out of memory. Matching `image_size` must be a
   multiple of the checkpoint's patch size and at most 1024; omit it to use the model size.

## Interpret results

- Retrieval is based on visual features and a query IMAGE. Text descriptions do not
  directly specify queries for this API.
- Evaluation freezes the image backbone. Linear probing fits a logistic regression;
  kNN uses labeled reference images. Train/test path overlap is rejected.
- Match scores indicate semantic similarity. Geometric registration, object identity,
  and geospatial accuracy require additional evidence. Return pixel coordinates as pixels.
- Inputs are RGB image files. Prepare RGB composites or tiles separately for multispectral
  imagery and large georeferenced rasters; the API resizes each entire input image.
