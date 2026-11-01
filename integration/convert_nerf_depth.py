import gzip
import json
from pathlib import Path

import cv2
import numpy as np

SOURCE = Path("outputs/nerfacto_2000/garden_depth_export/train/raw-depth")
DEST = Path("datasets/garden/nerf_invdepth")
PARAMS = Path("datasets/garden/sparse/0/depth_params.json")

SCENE_SCALE = 0.22847909104814731
MAX_DEPTH = 100.0

DEST.mkdir(parents=True, exist_ok=True)
calibration = {}
converted = 0

for source in sorted(SOURCE.glob("*.npy.gz")):
    with gzip.open(source, "rb") as f:
        depth = np.load(f).squeeze().astype(np.float32)

    valid = np.isfinite(depth) & (depth > 0) & (depth < MAX_DEPTH)

    # Convert Nerfstudio-scaled ray depth into inverse COLMAP-scale depth.
    invdepth = np.zeros_like(depth, dtype=np.float32)
    # Convert normalized-ray distance to camera-axis depth.
    h, w = depth.shape
    fx = 3844.89877696 * (w / 5187)
    fy = 3852.35617924 * (h / 3361)
    cx = 2593.5 * (w / 5187)
    cy = 1680.5 * (h / 3361)

    yy, xx = np.indices((h, w))
    ray_norm = np.sqrt(
        1.0 + ((xx - cx) / fx)**2 + ((yy - cy) / fy)**2
    )

    invdepth[valid] = SCENE_SCALE * ray_norm[valid] / depth[valid]

    # Store inverse depth as 16-bit PNG.
    encoded = np.clip(invdepth * 65536.0, 0, 65535).astype(np.uint16)

    name = source.name.removesuffix(".npy.gz")
    cv2.imwrite(str(DEST / f"{name}.png"), encoded)

    calibration[name] = {"scale": 1.0, "offset": 0.0}
    converted += 1

PARAMS.write_text(json.dumps(calibration, indent=2))

print("Converted depth maps:", converted)
print("Output directory:", DEST)
print("Calibration file:", PARAMS)
