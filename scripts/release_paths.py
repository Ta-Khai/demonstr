from app import __version__
from app.config import resource_root


def distribution_dir():
    # Versioned output leaves a user's running previous build untouched.
    return resource_root()/"dist"/__version__/"BearingDiagnostics"
