import os


def get_root_dir() -> str:
    """Project root directory inferred from current file path."""
    return os.path.abspath(__file__).split('svwam_data')[0][:-1]


def get_data_dir() -> str:
    """Data directory read from env var ``SVWAM_DATA_DIR`` with fallback."""
    return os.environ.get('SVWAM_DATA_DIR', './data/')
