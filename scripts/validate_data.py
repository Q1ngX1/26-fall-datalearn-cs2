"""Public entry point for validating the frozen prediction data release."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("validate_rain_outputs.py")), run_name="__main__")
