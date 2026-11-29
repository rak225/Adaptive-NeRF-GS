from pathlib import Path
import yaml
from nerfstudio.scripts.train import main

if __name__ == "__main__":
    with Path(__file__).resolve().parent / "nerfacto_bicycle_2x_config.yml".open() as f:
        config = yaml.load(f, Loader=yaml.UnsafeLoader)

    print("Experiment:", config.experiment_name, flush=True)
    print("Resuming from:", config.load_checkpoint, flush=True)
    print("Additional iterations:", config.max_num_iterations, flush=True)
    print(
        "Downscale factor:",
        config.pipeline.datamanager.dataparser.downscale_factor,
        flush=True,
    )
    print("Output:", config.output_dir, flush=True)

    main(config)
