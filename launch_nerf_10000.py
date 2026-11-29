from pathlib import Path
import yaml
from nerfstudio.scripts.train import main

if __name__ == "__main__":
    with Path("nerfacto_10000_config.yml").open() as f:
        config = yaml.load(f, Loader=yaml.UnsafeLoader)

    print("Resuming from:", config.load_checkpoint, flush=True)
    print("Target iterations:", config.max_num_iterations, flush=True)

    main(config)
