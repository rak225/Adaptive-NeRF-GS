from pathlib import Path
import yaml
from nerfstudio.scripts.train import main

if __name__ == "__main__":
    with Path(__file__).resolve().parent / "nerfacto_room_config.yml".open() as f:
        config = yaml.load(f, Loader=yaml.UnsafeLoader)

    print("Starting Room NeRF training", flush=True)
    print(f"Dataset: {config.pipeline.datamanager.dataparser.data}", flush=True)
    print(f"Iterations: {config.max_num_iterations}", flush=True)
    print(f"GPUs: {config.machine.num_devices}", flush=True)
    print(f"Output: {config.output_dir}", flush=True)

    main(config)
