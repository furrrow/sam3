import os
import time

import sam3
import torch
import glob
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from collections import deque
from sam3.model_builder import build_sam3_video_predictor
from sam3.visualization_utils import (
    load_frame,
    prepare_masks_for_visualization,
    visualize_formatted_frame_output,
    save_masklet_video,
)
from tqdm import tqdm

from scripts.inference.stream_handler import FrameStatus, InputStreamHandler

# font size for axes titles
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["figure.titlesize"] = 12

def propagate_in_video(predictor, session_id):
    # we will just propagate from frame 0 to the end of the video
    outputs_per_frame = {}
    for response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        outputs_per_frame[response["frame_index"]] = response["outputs"]

    return outputs_per_frame


def abs_to_rel_coords(coords, IMG_WIDTH, IMG_HEIGHT, coord_type="point"):
    """Convert absolute coordinates to relative coordinates (0-1 range)

    Args:
        coords: List of coordinates
        coord_type: 'point' for [x, y] or 'box' for [x, y, w, h]
    """
    if coord_type == "point":
        return [[x / IMG_WIDTH, y / IMG_HEIGHT] for x, y in coords]
    elif coord_type == "box":
        return [
            [x / IMG_WIDTH, y / IMG_HEIGHT, w / IMG_WIDTH, h / IMG_HEIGHT]
            for x, y, w, h in coords
        ]
    else:
        raise ValueError(f"Unknown coord_type: {coord_type}")

def main():
    sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
    predictor = build_sam3_video_predictor()

    prompt1 = "person"
    prompt2 = "robot dog"
    video_name = "webcam"

    save_video_toggle = True
    stream_type = "webcam"  # ["yarp", "video", "webcam"]
    video_path = None
    webcam_index = 0
    yarp_port = "/sam3/rgbImage:i"

    set_fps = 5
    # Initialize input source
    src = InputStreamHandler(
        kind=stream_type,
        video_path=video_path,
        webcam_index=webcam_index,
        fps_request=set_fps,
        yarp_port_name=yarp_port,
    )
    print(f"Opening source: {stream_type}")
    src.open()

    peak_memory = 0
    frame_idx = 0

    frame_timestamps = []  # To compute output fps
    video_frames = []  # Buffer of frames for final video save
    # max_buffer_size = 60*5
    warmup_size = set_fps*3
    observation_window = set_fps * 5
    image_queue = deque(maxlen=observation_window)
    stop_processing = False
    prev_time = time.time()
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            while stop_processing is not True:
                # Read frame (RGB)
                stream_buffer = src.read()
                if stream_buffer.status == FrameStatus.NO_FRAME:
                    # YARP: no new frame yet; try again.
                    continue
                if stream_buffer.status == FrameStatus.EOS:
                    # End of stream for video/webcam or closed YARP port.
                    break

                # Calculate FPS
                current_time = time.time()
                fps = 1 / (current_time - prev_time)
                prev_time = current_time

                frame_rgb = stream_buffer.frame
                image_queue.append(Image.fromarray(frame_rgb))

                print(f"image queue len: {len(image_queue)} / {warmup_size}")
                # make sure we have a minimum number of image frames to start with
                if len(image_queue) < warmup_size:
                    continue

                video_frame_list = list(image_queue)

                response = predictor.handle_request(
                    request=dict(
                        type="start_session",
                        resource_path=[video_frame_list],
                    )
                )
                session_id = response["session_id"]
                # add prompt
                response = predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=frame_idx,
                        text=prompt1,
                    )
                )
                out = response["outputs"]
                plt.close("all")
                render_frame = visualize_formatted_frame_output(
                    0,
                    video_frame_list,
                    outputs_list=[prepare_masks_for_visualization({0: out})],
                    titles=["SAM 3 Dense Tracking outputs"],
                    figsize=(6, 4),
                    render=False,
                )
                # now we propagate the outputs from frame 0 to the end of the video and collect all outputs
                outputs_per_frame = propagate_in_video(predictor, session_id)
                # Update running statistics
                frame_idx += 1
                frame_timestamps.append(time.time())
                if save_video_toggle:
                    video_frames.append(cv2.cvtColor(render_frame, cv2.COLOR_RGB2BGR))
                current_peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 3  # GB
                peak_memory = max(peak_memory, current_peak_memory)
                print(
                    f"Processed frame {frame_idx}. "
                    f"Current peak memory: {current_peak_memory:.2f} GB, "
                    f"Overall peak memory: {peak_memory:.2f} GB."
                )

                _ = predictor.handle_request(
                    request=dict(
                        type="reset_session",
                        session_id=session_id,
                    )
                )

                if save_video_toggle:
                    if len(frame_timestamps) >= 2:
                        elapsed = frame_timestamps[-1] - frame_timestamps[0]
                        # Use average FPS over the whole run
                        effective_fps = (len(frame_timestamps) - 1) / elapsed
                    else:
                        effective_fps = set_fps
                    height, width = render_frame.shape[:2]
                    out = cv2.VideoWriter(
                        f"{video_name}_{frame_idx}_sam3.mp4",
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        effective_fps,  # FPS
                        (width, height)
                    )
                # finally, we reformat the outputs for visualization and plot the outputs every 60 frames
                outputs_per_frame_masked = prepare_masks_for_visualization(outputs_per_frame)

                plt.close("all")
                for fr_idx, frame in enumerate(tqdm(outputs_per_frame)):
                    render_frame = visualize_formatted_frame_output(
                        fr_idx,
                        video_frame_list[:observation_window],
                        outputs_list=[outputs_per_frame],
                        titles=[f"SAM3 Dense: {prompt1}"],
                        figsize=(6, 4),
                        render=False,
                    )
                    if save_video_toggle:
                        out.write(render_frame)
                if save_video_toggle:
                    out.release()

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt received, stopping processing gracefully...")

    finally:
        # Source cleanup
        src.close()




    # # finally, close the inference session to free its GPU resources
    # # (you may start a new session on another video)
    # _ = predictor.handle_request(
    #     request=dict(
    #         type="close_session",
    #         session_id=session_id,
    #     )
    # )
    # # after all inference is done, we can shutdown the predictor
    # # to free up the multi-GPU process group
    # predictor.shutdown()


if __name__ == '__main__':
    main()
