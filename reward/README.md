##  🚀 Quick Started

### 1. Environment Set Up
```bash
cd reward
conda create -n AnimeReward python=3.10
conda activate AnimeReward
sh run_env.sh
```

### 2. Download Pretrained Weights

Please download our checkpoints from [HuggingFace](https://huggingface.co/IndexTeam/Index-anisora/tree/main/reward/weights) or [ModelScope](https://modelscope.cn/models/bilibili-index/Index-anisora/files) and put it in `./weights/`.

Please see [README.md](./character/README.md) from the character part for checkpoints download and data preparation.


### 3. Scoring for a single image-video case.

Run with the bundled demo assets (defaults):

```bash
python reward_infer.py
```

Or evaluate your own generated video and reference image:

```bash
python reward_infer.py \
    --video_path /path/to/video.mp4 \
    --image_path /path/to/reference.png \
    --prompt "Your video generation prompt" \
    --output_path result
```

### 4. Batch evaluation (e.g. AniSora-Benchmark)

Prepare a JSONL manifest where each line contains `video_path`, `prompt`, and an optional `image_path` / `id`:

```json
{"id": "sample_001", "video_path": "/path/to/sample_001.mp4", "image_path": "/path/to/sample_001.png", "prompt": "..."}
```

Then run:

```bash
python reward_infer.py --input_jsonl manifest.jsonl --output_path result
```

Per-video scores will be written to `result/eval_results.jsonl`.
