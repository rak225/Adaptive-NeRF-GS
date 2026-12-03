import os
import sys
import time
import json
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gaussian-splatting"))

from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from gaussian_renderer import GaussianModel, render
from utils.general_utils import safe_state
from render import SPARSE_ADAM_AVAILABLE

parser = ArgumentParser(description="3DGS rendering FPS benchmark")
model = ModelParams(parser, sentinel=True)
pipeline = PipelineParams(parser)
parser.add_argument("--iteration", default=30000, type=int)
parser.add_argument("--repeats", default=5, type=int)
parser.add_argument("--quiet", action="store_true")

args = get_combined_args(parser)
safe_state(args.quiet)

dataset = model.extract(args)
pipe = pipeline.extract(args)

with torch.no_grad():
    gaussians = GaussianModel(dataset.sh_degree)

    scene = Scene(
        dataset,
        gaussians,
        load_iteration=args.iteration,
        shuffle=False
    )

    views = scene.getTestCameras()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(
        bg_color, dtype=torch.float32, device="cuda"
    )

    def render_view(view):
        return render(
            view,
            gaussians,
            pipe,
            background,
            use_trained_exp=dataset.train_test_exp,
            separate_sh=SPARSE_ADAM_AVAILABLE
        )["render"]

    # Warm up the GPU before timing.
    for view in views:
        render_view(view)

    torch.cuda.synchronize()

    # Measure rendering without loading models or saving images.
    start = time.perf_counter()

    for _ in range(args.repeats):
        for view in views:
            render_view(view)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    frames = len(views) * args.repeats

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "iteration": args.iteration,
        "test_views": len(views),
        "repeats": args.repeats,
        "total_frames": frames,
        "elapsed_seconds": elapsed,
        "fps": frames / elapsed,
        "milliseconds_per_frame": 1000 * elapsed / frames,
        "gaussian_count": int(gaussians.get_xyz.shape[0]),
        "image_width": views[0].image_width,
        "image_height": views[0].image_height
    }

    print(json.dumps(results, indent=4))

    with open(os.path.join(dataset.model_path, "fps_results.json"), "w") as f:
        json.dump(results, f, indent=4)
