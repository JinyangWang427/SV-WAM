import argparse


DEFAULT_CONFIG = (
    "svwam.configs."
    "autodrive_6view_train_448x224_2hz_softdac_action12"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch SV-WAM training from a config module.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Python config module path.")
    args = parser.parse_args()
    from svwam_engine import launch_from_config

    launch_from_config(args.config)


if __name__ == "__main__":
    main()
