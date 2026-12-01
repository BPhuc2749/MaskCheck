"""
Restore MaskCheck custom modules in Ultralytics 8.4.204.

Run in a NEW environment before importing or loading the
YOLOv8s-P2-CA-WIoUv3 model in a notebook.

This modifies only the installed Ultralytics package,
never the MaskCheck dataset or model weights.
"""

from pathlib import Path
import hashlib
import shutil
import ultralytics

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"

assert ultralytics.__version__ == "8.4.204", (
    "Expected Ultralytics 8.4.204"
)

ULTRA = Path(ultralytics.__file__).resolve().parent

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)
    return h.hexdigest()

def install_exact(source, destination):
    assert source.is_file(), source

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if destination.exists():
        assert sha256(source) == sha256(destination), (
            "Different custom module already installed: "
            + str(destination)
        )
    else:
        shutil.copy2(source, destination)

    assert sha256(source) == sha256(destination)

install_exact(
    SRC / "coordatt.py",
    ULTRA / "nn/modules/coordatt.py"
)

install_exact(
    SRC / "maskcheck_p2ca_trainer.py",
    ULTRA /
    "models/yolo/detect/maskcheck_p2ca_trainer.py"
)

install_exact(
    SRC / "wiou_v3_maskcheck.py",
    ULTRA / "utils/wiou_v3_maskcheck.py"
)

tasks_file = ULTRA / "nn/tasks.py"

import_line = (
    "from ultralytics.nn.modules.coordatt import CoordAtt"
)

tasks_source = tasks_file.read_text(
    encoding="utf-8"
)

if import_line not in tasks_source:
    tasks_file.write_text(
        tasks_source.rstrip()
        + "\n\n"
        + import_line
        + "  # MASKCHECK_P2CA\n",
        encoding="utf-8"
    )

assert import_line in tasks_file.read_text(
    encoding="utf-8"
)

print("MASKCHECK_CUSTOM_MODULES_INSTALLED: PASS")
print("Ultralytics:", ultralytics.__version__)
print("Restart notebook kernel before importing YOLO.")
