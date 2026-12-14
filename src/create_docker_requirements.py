"""
Practical 11 - Generate the Docker runtime dependency file.

Purpose:
    A container should install ONLY the direct packages the API needs at
    pinned versions - not a copy of the whole Windows .venv (which has
    Windows binaries and development-only tools).

Critical check:
    The saved model was serialized with specific pandas / scikit-learn /
    joblib versions recorded in models/metadata.json (Practical 09).
    If the current environment differs, stop instead of silently writing
    a requirements file that could fail to load the model in Docker.
"""

from pathlib import Path
from importlib.metadata import version
import json
import platform

ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "models" / "metadata.json"
OUTPUT_PATH = ROOT / "requirements-docker.txt"

metadata = json.loads(
    METADATA_PATH.read_text(encoding="utf-8")
)

# Check that the current environment matches the model's
# recorded library versions (manual 6.2).
checks = {
    "pandas": "pandas_version",
    "scikit-learn": "scikit_learn_version",
    "joblib": "joblib_version"
}
for package, metadata_key in checks.items():
    installed_version = version(package)
    saved_version = metadata.get(metadata_key)

    if saved_version and installed_version != saved_version:
        raise RuntimeError(
            f"{package} version mismatch: model metadata has "
            f"{saved_version}, current environment has "
            f"{installed_version}. Use the model's original environment."
        )

# Pin direct packages used by the API and model.
packages = [
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("joblib", "joblib"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "scikit-learn")
]
lines = [
    f"{requirement_name}=={version(distribution_name)}"
    for requirement_name, distribution_name in packages
]
OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

# The base image to use should match this Python major.minor family.
python_version = platform.python_version()
print("Docker dependency file created:", OUTPUT_PATH)
print("Python version used by this environment:", python_version)
print("Use a matching Python major.minor image, for example:")
print(f"python:{platform.python_version_tuple()[0]}."
      f"{platform.python_version_tuple()[1]}-slim")
print("\n".join(lines))
