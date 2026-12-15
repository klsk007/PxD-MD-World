"""Run from the checkout with the project and upstream sources on PYTHONPATH."""

from pathlib import Path

from pxd_md_world.cli import main

if __name__ == "__main__":
    main(default_output=Path(__file__).with_name("latent_md_benchmark.json"))
