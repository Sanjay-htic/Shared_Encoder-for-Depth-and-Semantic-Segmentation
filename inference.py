"""Convenience launcher for the repository-level inference script.

Run from this directory with:
python inference.py --checkpoint depth_training_output/best_model.pt --image ../spine_dataset/rgb/rgb_0000.png --dataset-root ../spine_dataset
"""
from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "inference.py"), run_name="__main__")
