import sys
from pathlib import Path
import yaml
from nerfstudio.scripts.train import main

if __name__ == "__main__":
    gpus = int(sys.argv[1])
    assert gpus in (1, 2, 4)

    with Path(__file__).resolve().parent / f"bicycle_scaling_{gpus}gpu.yml".open() as f:
        config = yaml.load(f, Loader=yaml.UnsafeLoader)

    print(f"Bicycle benchmark: {gpus} GPU(s)", flush=True)
    print(f"Dataset: {config.pipeline.datamanager.dataparser.data}", flush=True)
    print(f"Iterations: {config.max_num_iterations}", flush=True)
    print(
        f"Rays per GPU: {config.pipeline.datamanager.train_num_rays_per_batch}",
        flush=True,
    )
    print(f"Checkpoint: {config.load_checkpoint}", flush=True)

    main(config)
