from importlib import metadata, util


def _is_package_available(name: str) -> tuple[bool, str | None]:
    if util.find_spec(name) is None:
        return False, None
    try:
        return True, metadata.version(name)
    except metadata.PackageNotFoundError:
        return True, None


_lerobot_available, _lerobot_version = _is_package_available("lerobot")


def is_lerobot_available() -> bool:
    """Check if the optional dependency 'lerobot' is available in the expected
    version.
    """
    if not _lerobot_available:
        return False
    if _lerobot_version != '0.3.2':
        return False
    return True
