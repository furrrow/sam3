# SAM3 Realtime Branch

![sam3-real-time](https://github.com/user-attachments/assets/f2a01527-c1c8-486f-9a10-cbed1ca6a2b4)

This repository is from [SAM3-realtime](https://github.com/matteo-tafuro/sam3-realtime) which transforms [SAM3](https://github.com/facebookresearch/sam3)’s offline video inference into a live, real-time streaming pipeline. Instead of preloading and processing an entire video sequence offline, it ingests frames incrementally and performs per-frame inference on the fly. This allows SAM3 to work with any live video source (e.g. webcams, RTSP streams, [YARP](https://www.yarp.it/latest/index.html) ports), enabling online operation and expanding use cases to robotics, teleoperation, live surveillance, AR/VR and real-time content creation.

## Installation
Unlike using pixi, my repo retains the same pyproject.toml as my regular SAM3 branch, 
and I use [uv](https://docs.astral.sh/uv/getting-started/installation/) for package management.

## Quick Start
Install UV & sync project
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

⚠️ Before using SAM 3, please request access to the checkpoints on the SAM 3
Hugging Face [repo](https://huggingface.co/facebook/sam3). Once accepted, you
need to be authenticated to download the checkpoints. You can do this by running
the following [steps](https://huggingface.co/docs/huggingface_hub/en/quick-start#authentication)
(e.g. `hf auth login` after generating an access token.)


### Demo Notebook
Mirroring the original demo notebooks, `examples/sam3_stream_predictor_example.ipynb` demonstrates how to run SAM3 in real-time on a video stream. The notebook loads a video file, starts a streaming session, adds a text prompt on frame 0 and pushes frames incrementally, running per-frame inference with optional visualization and FPS reporting.

### CLI Script
For a command-line run, use `scripts/inference/video_stream.py`. It mirrors the notebook flow: opens a live source (webcam/video/YARP), starts a streaming session, adds a text prompt on the first frame and performs per-frame inference (with optional visualization and saving). Note that you can also potentially add more textual prompts in later frames.

- Basic webcam example:
  - `python scripts/inference/video_stream.py --stream_type webcam --webcam_index 0 --viz_results --save_video`
- my example:
```bash
python scripts/inference/video_stream.py --text_prompt "people and robots" --stream_type video --video_path /home/jim/Videos/corridoor_omni_ft_1_left.mp4 --run_output_name corridoor_omni_ft_1_left --viz_results --no_save_images
```
```bash
python scripts/inference/video_stream.py --text_prompt "people and robots" --stream_type video --video_path /home/jim/Videos/mdday_20260425_101241_left.mp4 --run_output_name mdday_20260425_101241_left --viz_results  --no_save_images
```

- Flags of interest:
  - `--stream_type {webcam|video|yarp}`: choose the input source
  - `--video_path PATH`: path to a video file when `--stream_type video`
  - `--viz_results`: display live overlays
  - `--save_images` / `--save_video`: store outputs under `outputs/<run_id>/`
  - `--run_output_name NAME`: set a custom run id (else datetime is used)

## Current Limitations and Known Issues
- **Single-GPU streaming:** The provided streaming predictor targets one GPU. Multi-GPU support exists in the base model but isn’t integrated into the streaming predictor yet.
- **Memory leaking**: There seems to be a memory leak during long streaming sessions. The cause is under investigation. I got an OOM after ~5 minutes of streaming at 480p on a NVIDIA GeForce RTX 3090.
