"""Public entry point for the existing, checksum-validated feature pipeline."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("prepare_rain_data.py")), run_name="__main__")
