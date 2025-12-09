import time

import mss
import numpy as np
import cv2
import torch

# TODO: adjust these to roughly cover your Balatro window.
# Start with your full monitor, then tighten.
MONITOR_REGION = {
    "top": 30,    # distance from top of screen in pixels
    "left": 0,   # distance from left of screen in pixels
    "width": 1280, # width of capture region
    "height": 665  # height of capture region
}

TARGET_W = 160
TARGET_H = 90

def frame_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    """
    Convert BGR numpy frame to normalized PyTorch tensor (C, H, W).
    """
    # BGR -> RGB
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    # Resize
    frame = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    # Normalize to [0,1]
    frame = frame.astype(np.float32) / 255.0
    # HWC -> CHW
    frame = np.transpose(frame, (2, 0, 1))
    # To tensor
    return torch.from_numpy(frame)  # shape: (3, H, W)

def main():
    sct = mss.mss()
    prev_time = time.time()
    frame_count = 0

    print("Starting capture loop. Press 'q' in the window to quit.")

    while True:
        # Grab the region
        raw = sct.grab(MONITOR_REGION)
        frame = np.array(raw)[:, :, :3]  # discard alpha

        # Show in a window so you can adjust the crop
        cv2.imshow("Balatro Capture", frame)

        # Convert to tensor (this is what you'll feed the model later)
        tensor = frame_to_tensor(frame)
        # Just to verify:
        frame_count += 1
        if frame_count % 30 == 0:
            now = time.time()
            fps = frame_count / (now - prev_time)
            print(f"Tensor shape: {tensor.shape}, approx FPS: {fps:.1f}")
            frame_count = 0
            prev_time = now

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
