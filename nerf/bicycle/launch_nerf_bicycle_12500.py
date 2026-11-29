from pathlib import Path
import yaml
from nerfstudio.scripts.train import main

if __name__ == "__main__":
    with Path(__file__).resolve().parent / "nerfacto_bicycle_12500_config.yml".open() as f:
        config = yaml.load(f, Loader=yaml.UnsafeLoader)

    print("Resuming from:", config.load_checkpoint, flush=True)
    print("Additional iterations:", config.max_num_iterations, flush=True)
    print("Expected final checkpoint: step 12499", flush=True)

    main(config)
