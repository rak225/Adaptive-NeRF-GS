from pathlib import Path
import yaml
from nerfstudio.scripts.train import main

if __name__ == "__main__":
    with Path(__file__).resolve().parent / "nerfacto_kitchen_config.yml".open() as f:
        config = yaml.load(f, Loader=yaml.UnsafeLoader)

    print("Dataset:", config.pipeline.datamanager.dataparser.data, flush=True)
    print("Training iterations:", config.max_num_iterations, flush=True)
    print("Starting checkpoint:", config.load_checkpoint, flush=True)

    main(config)
