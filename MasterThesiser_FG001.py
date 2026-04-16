# %% [code] {"execution":{"iopub.status.busy":"2026-04-16T08:05:47.371988Z","iopub.execute_input":"2026-04-16T08:05:47.372367Z","iopub.status.idle":"2026-04-16T08:07:15.291330Z","shell.execute_reply.started":"2026-04-16T08:05:47.372337Z","shell.execute_reply":"2026-04-16T08:07:15.290374Z"}}
import os
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from skimage import io, color

# ============================================================
# 1. Differential Box Counting (Corrected Implementation)
# ============================================================

def differential_box_counting(image_path):
    try:
        # ---- Load image ----
        img = io.imread(image_path)

        # Convert to grayscale if needed
        if img.ndim == 3:
            img = color.rgb2gray(img)

        # Normalize WITHOUT destroying precision
        img = img.astype(np.float64)
        img = (img - img.min()) / (img.max() - img.min())

        # Scale to gray levels (still float, not uint8)
        G = 256
        img = img * (G - 1)

        M, N = img.shape

        # Ensure square by cropping (NOT resizing)
        size = min(M, N)
        img = img[:size, :size]
        M = size

        # ---- Use powers of 2 for box sizes ----
        max_power = int(np.log2(M)) - 2
        r_values = 2 ** np.arange(1, max_power)

        N_r = []

        # ---- Differential Box Counting ----
        for r in r_values:
            num_blocks = M // r
            total_boxes = 0

            # intensity axis (the height of the box in the third dimension)
            c = G / r

            for i in range(num_blocks):
                for j in range(num_blocks):
                    block = img[i*r:(i+1)*r, j*r:(j+1)*r]

                    g_max = np.max(block)
                    g_min = np.min(block)

                    n_ij = int(np.floor((g_max - g_min) / c) + 1)
                    total_boxes += n_ij

            N_r.append(total_boxes)

        # ---- Regression (log-log) ----
        log_r = np.log(1 / r_values)
        log_N = np.log(N_r)

        slope, intercept, r_value, p_value, std_err = linregress(log_r, log_N)

        return {
            "FD": slope,
            "R2": r_value ** 2,
            "image": img,
            "log_r": log_r,
            "log_N": log_N
        }

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


# ============================================================
# 2. Dataset Processing (Statistically Meaningful)
# ============================================================

DATASET_ROOT = "/kaggle/input/datasets/masoudnickparvar/brain-tumor-mri-dataset/Training"
CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]

results = {}

print("\nProcessing dataset...\n")

for tumor_type in CLASSES:
    image_paths = glob.glob(os.path.join(DATASET_ROOT, tumor_type, "*"))

    if len(image_paths) == 0:
        print(f"No images found for {tumor_type}")
        continue

    # ---- Take multiple samples instead of one ----
    sample_size = min(30, len(image_paths))
    sampled_paths = random.sample(image_paths, sample_size)

    fd_values = []

    for path in sampled_paths:
        output = differential_box_counting(path)
        if output is not None:
            fd_values.append(output["FD"])

    # ---- Statistical summary ----
    mean_fd = np.mean(fd_values)
    std_fd = np.std(fd_values)

    results[tumor_type] = (mean_fd, std_fd)

    print(f"{tumor_type:<12} → Mean FD = {mean_fd:.4f}, Std = {std_fd:.4f}")


# ============================================================
# 3. Ranking (More Reliable)
# ============================================================

print("\n--- Structural Complexity Ranking ---")

sorted_results = sorted(results.items(), key=lambda x: x[1][0], reverse=True)

for cls, (mean_fd, std_fd) in sorted_results:
    print(f"{cls:<12} → FD = {mean_fd:.4f} ± {std_fd:.4f}")
