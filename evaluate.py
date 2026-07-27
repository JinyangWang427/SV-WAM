import runpy
from pathlib import Path


def main() -> None:
    script = Path(__file__).resolve().parent / "scripts" / "eval_nuscenes_wam_pwm_clean.py"
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
