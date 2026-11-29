import sys
from pathlib import Path

import yaml
from nerfstudio.scripts.train import main

if __name__ == "__main__":
    gpus = int(sys.argv[1])
    assert gpus in (1, 2, 4)

    path = Path(__file__).resolve().parent / f"garden_scaling_{gpus}gpu.yml"

    with path.open() as f:
        config = yaml.load(f, Loader=yaml.UnsafeLoader)

    print(f"Garden benchmark: {gpus} GPU(s)", flush=True)
    print(f"Iterations: {config.max_num_iterations}", flush=True)
    print(
        f"Rays per GPU: "
        f"{config.pipeline.datamanager.train_num_rays_per_batch}",
        flush=True,
    )
    print(f"Output: {config.output_dir}", flush=True)

    main(config)
