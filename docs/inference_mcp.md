# DINOv2 추론 CLI, MCP, 스킬

학습된 모델로 유사 영상 검색, 장면 분류 평가, 패치 특징 매칭을 실행합니다.
세 기능은 `dinov2/inference`의 공통 구현을 사용합니다. 기존 학습 코드와
노트북은 그대로 사용할 수 있습니다.

## 설치

Python 3.10 이상 환경에서 프로젝트 루트를 기준으로 실행합니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[mcp]'
.venv/bin/dinov2-rs status
```

추론용 의존성은 `setup.py`의 extras에 따로 정의되어 있습니다. 기존
`requirements.txt`에는 특정 서버의 로컬 경로와 학습 관련 패키지가 포함되어
있으므로 위 설치 명령을 사용합니다. CUDA에서는 해당 환경에 맞는 PyTorch와
torchvision을 먼저 설치해 사용할 수 있습니다. 추론에는 DeepSpeed나 FAISS,
xFormers가 필요하지 않습니다. MCP는 공식 Python SDK의 1.x 인터페이스를 사용합니다.

기본 모델은 `KevinCha/dinov2-vit-small-remote-sensing`의 student backbone입니다.
첫 추론 시 Hugging Face에서 가중치를 다운로드하고, 이후 캐시를 재사용합니다.
`--model-path`에는 이 프로젝트 형식의 로컬 Safetensors 체크포인트도 지정할 수
있습니다. 설정과 환경변수는 [스킬의 사용 참조](../skills/remote-sensing-dinov2/references/usage.md)에
정리되어 있습니다.

## 유사 영상 검색

```bash
.venv/bin/dinov2-rs build-index \
  --image-dir /data/images \
  --index-path artifacts/images.npz \
  --batch-size 32

.venv/bin/dinov2-rs search \
  --query-image /data/query.jpg \
  --index-path artifacts/images.npz \
  --top-k 10
```

하위 폴더까지 JPG/PNG/TIFF/BMP/WebP 이미지를 찾고, RGB 변환과 결정적인
리사이즈·정규화 후 CLS 특징을 저장합니다. 검색 결과에는 영상의 절대 경로와
순위, 제곱 L2 거리가 포함됩니다. 기본값은 원래 예제와 같은 L2이며,
색인 생성 시 `--metric cosine`을 지정하면 코사인 유사도를 사용합니다.
질의 영상과 경로가 같은 항목은 기본적으로 제외하며, `--include-self`로 포함합니다.

색인의 모델·revision·backbone·전처리가 현재 설정과 다르면 검색을 중단합니다.
거리 행렬은 나누어 계산하지만 전체 특징 배열은 RAM에 읽습니다. 특징 배열의
크기는 대략 `영상 수 × 특징 차원 × 4바이트`입니다.

## 장면 분류 평가

기존 `linprob_data_lists`와 같은 형식의 학습·평가 목록을 사용합니다.
각 행은 `상대영상경로,정수라벨`이며 헤더는 없습니다.

```bash
.venv/bin/dinov2-rs evaluate \
  --data-root /data/RESISC \
  --train-text linprob_data_lists/RESISC/train.txt \
  --test-text linprob_data_lists/RESISC/test.txt \
  --report-path artifacts/resisc-evaluation.json \
  --method both --k 20
```

특징 추출기는 고정하고 kNN 및 로지스틱 회귀 분류기를 평가합니다. `--method
knn` 또는 `--method linear`로 하나만 실행할 수 있습니다. 학습·평가 목록에
동일 영상 경로가 있으면 오류를 반환하고, k가 학습 영상 수보다 크면 가능한
개수로 줄입니다. 경로가 다른 중복 영상까지 판별하지는 않습니다.
반환 JSON에는 정확도(%), macro F1, 영상 수, 실제 사용한 k가 포함되고,
저장된 보고서에는 클래스별 지표, 혼동행렬, 영상별 예측도 들어 있습니다.

## 패치 특징 매칭

```bash
.venv/bin/dinov2-rs match \
  --image-a /data/a.jpg --image-b /data/b.jpg \
  --output-image artifacts/matches.png \
  --report-path artifacts/matches.json \
  --max-matches 50 --min-similarity 0.6
```

패치 특징의 코사인 유사도와 양방향 최근접 조건으로 후보를 골라 연결선을
표시합니다. JSON의 `point_a`, `point_b`는 각각 **원본 영상 픽셀 좌표**이며
패치 중심을 가리킵니다. 가로 방향이 x, 세로 방향이 y입니다. 유사도 임계값을
넘는 후보가 없으면 0개 결과와 미리보기 이미지를 저장합니다.

`--image-size`를 생략하면 모델의 기본 크기를 사용합니다. 더 큰 크기는
해당 모델 patch size의 배수이면서 1024 이하로 지정합니다. `--one-way`는
양방향 조건을 해제합니다. 매칭은 의미적 대응 후보이므로 실제 정합 성능이나
지리적 정확도가 검증된 것으로 해석하지 않습니다.

## MCP 연결 파일

[examples/mcp/stdio.json](../examples/mcp/stdio.json)의 실행 경로를 실제 프로젝트
절대 경로로 바꿔 MCP 호스트에 추가할 수 있습니다. 이 프로젝트는 사용자
설정을 자동으로 변경하지 않습니다.

```bash
.venv/bin/dinov2-rs-mcp --device auto
```

제공 도구:

| 도구 | 기능 |
| --- | --- |
| `dinov2_status` | 설정·패키지 버전 확인. 모델 가중치 로딩 없음 |
| `build_image_index` | 영상 폴더를 새로운 NPZ 색인으로 저장 |
| `search_similar_images` | 저장된 색인에서 유사 영상 검색 |
| `evaluate_scene_classification` | 분류 평가 및 JSON 보고서 저장 |
| `match_image_features` | 매칭 좌표, PNG 미리보기와 JSON 보고서 생성 |

서버는 첫 추론 때 모델을 로딩하고 이후 선택된 backbone 하나를 유지합니다.
동시 요청의 추론은 직렬 처리합니다. 표준 출력은 MCP 통신에 사용됩니다.
로컬 HTTP가 필요하면 `--transport streamable-http`로 실행하며 기본 주소는
`http://127.0.0.1:8000/mcp`입니다. 원격 GPU 서버에서 실행하면 입력·출력 경로도
그 서버의 파일시스템을 기준으로 지정해야 합니다.

## 스킬

[skills/remote-sensing-dinov2/SKILL.md](../skills/remote-sensing-dinov2/SKILL.md)에
에이전트의 기능 선택, MCP/CLI 호출, 결과 해석 절차를 담았습니다. 스킬 폴더를
사용할 에이전트의 스킬 위치로 복사하거나 연결할 수 있습니다. 프로젝트에
파일만 준비되어 있으며 Codex·Hermes의 사용자 설정에는 등록하지 않았습니다.

## 입출력과 검증

출력 파일은 새 경로만 허용합니다. 기존 파일을 덮어쓰지 않으며 보고서와
색인은 임시 파일에 완성한 뒤 공개합니다. 입력은 RGB 영상 기준이며,
대형 GeoTIFF 타일링, 다중분광 밴드 선택, 좌표계 처리는 별도로 준비합니다.

```bash
.venv/bin/python -m pip install -e '.[mcp,dev]'
.venv/bin/python -m pytest -q tests
```

테스트는 정답이 알려진 작은 특징 배열과 이미지로 검색·분류·좌표를 검증하고,
작은 무작위 DINOv2 체크포인트로 실제 모델 로딩과 CLI를 확인합니다. MCP의
메모리 내 도구 호출과 stdio 초기화도 검증합니다. 테스트 정확도는 실제
원격탐사 벤치마크 성능을 뜻하지 않습니다.

구현 시 13개 테스트가 통과했습니다. 기본 공개 ViT-S 체크포인트의 revision
`3fc71627a3f407f8d47fe039f1e9c502c1caedd6`을 CPU로 로딩하여 저장소의 예제
이미지 10장에 대한 색인 생성(384차원), 검색 3건 반환, 매칭 후보 10개 반환도
확인했습니다. stdio 및 localhost Streamable HTTP의 MCP 초기화·상태 조회·도구
목록을 검증했습니다. CUDA/MPS 추론과 실제 분류 데이터셋의 벤치마크 재평가는
이번 검증에 포함되지 않았습니다.

SDK 참고: [공식 MCP Python SDK 1.x](https://github.com/modelcontextprotocol/python-sdk/tree/v1.x).
