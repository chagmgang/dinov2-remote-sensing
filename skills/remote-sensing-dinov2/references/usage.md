# Commands and model configuration

Run in an environment with the project installed using `pip install -e '.[mcp]'`.
If working directly from a checkout, prefix commands with its `.venv/bin/` as needed.
All commands print JSON; inference diagnostics go to stderr. Put model options BEFORE
the subcommand. The same settings apply to `dinov2-rs-mcp`.

```bash
dinov2-rs status
dinov2-rs --device cpu build-index --image-dir /data/images --index-path /data/results/index.npz
dinov2-rs --device cpu search --query-image /data/query.png --index-path /data/results/index.npz --top-k 10
dinov2-rs --device cpu evaluate --data-root /data/scenes --train-text /data/train.txt --test-text /data/test.txt --report-path /data/results/evaluation.json --method both --k 20
dinov2-rs --device cpu match --image-a /data/a.png --image-b /data/b.png --output-image /data/results/matches.png --report-path /data/results/matches.json
```

Model options:

| Option | Environment variable | Default |
| --- | --- | --- |
| `--model-path` | `DINOV2_RS_MODEL` | `KevinCha/dinov2-vit-small-remote-sensing` |
| `--device` | `DINOV2_RS_DEVICE` | `auto` (CUDA, MPS, CPU in that order) |
| `--backbone` | `DINOV2_RS_BACKBONE` | `student` |
| `--revision` | `DINOV2_RS_REVISION` | Model default revision |
| `--local-files-only` | `DINOV2_RS_LOCAL_FILES_ONLY=1` | Disabled |

Use `HF_TOKEN` for gated/private Hugging Face checkpoints. Use a pinned revision when
repeatability matters. Only Safetensors checkpoints from this project's DINOv2 model
format are supported. A Facebook/Hugging Face built-in DINOv2 checkpoint has a different
parameter layout.

L2 is the retrieval/kNN default, matching the original examples; `build-index --metric
cosine` selects cosine retrieval. For evaluation `--metric cosine` changes kNN only;
linear probing uses the original CLS features. The index is a single NumPy NPZ file,
loaded with pickle disabled. Search is exact and chunked; the full feature array is
loaded into RAM. Plan storage/RAM for `4 × image_count × feature_dimension` bytes plus
paths and overhead.

Split lists contain one integer label per image, with no header:

```text
airport/image_001.jpg,0
harbor/image_002.jpg,1
```

For paths containing commas, quote the path using CSV syntax. Relative image paths
resolve against `--data-root`; split file paths resolve against the process directory.
No label map is inferred from directory names. Full per-image predictions, per-class
metrics, and confusion matrices are in the saved evaluation report.

MCP equivalents are `dinov2_status`, `build_image_index`, `search_similar_images`,
`evaluate_scene_classification`, and `match_image_features`. The server retains one
backbone and serializes inference calls. Use stdio by default:

```bash
dinov2-rs-mcp --device cuda
```

For an explicitly requested HTTP deployment, `--transport streamable-http` serves
`http://127.0.0.1:8000/mcp` by default. A remote host can also run the stdio process
through SSH; paths then refer to that host. These commands start the server; they do
not edit any agent's configuration.
