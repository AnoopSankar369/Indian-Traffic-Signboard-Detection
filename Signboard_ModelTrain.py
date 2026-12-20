from pathlib import Path
import shutil

import torch
from ultralytics import YOLO


# Paths are relative to this script's folder.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_YAML = PROJECT_DIR / "dataset" / "data.yaml"
WEIGHTS_FILE = PROJECT_DIR / "weights" / "best.pt"
EXPORT_DIR = PROJECT_DIR / "exports"
VALIDATION_DIR = PROJECT_DIR / "runs" / "validation"


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Check the path and make sure the file exists."
        )


def main() -> None:
    require_file(DATA_YAML)
    require_file(WEIGHTS_FILE)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = YOLO(str(WEIGHTS_FILE))
    model.to(device)

    # Validate the existing trained weights without starting a new training run.
    model.val(
        data=str(DATA_YAML),
        device=device,
        split="val",
        project=str(VALIDATION_DIR),
        name="val",
    )

    model.val(
        data=str(DATA_YAML),
        device=device,
        split="test",
        project=str(VALIDATION_DIR),
        name="test",
    )

    # Ultralytics writes the exported model beside the source weights.
    exported_file = Path(model.export(format="onnx", device=device))
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    destination = EXPORT_DIR / exported_file.name
    shutil.copy2(exported_file, destination)
    print(f"Exported model copied to: {destination}")


if __name__ == "__main__":
    main()
