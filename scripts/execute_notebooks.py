"""Execute paper notebooks in the current interpreter and export readable HTML."""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]


def execute(part="all", profile="standard", train_model=False):
    profile = "debug" if profile == "smoke" else profile
    os.environ["CS2_PART2_PROFILE"] = profile
    os.environ["CS2_RUN_PART2"] = "1" if train_model else "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    names = {"eda": "01_eda_report.ipynb", "model": "02_model_training.ipynb"}
    selected = list(names) if part == "all" else [part]
    with tempfile.TemporaryDirectory(prefix="cs2-kernel-") as temp:
        spec_dir = Path(temp) / "cs2-research"
        spec_dir.mkdir()
        (spec_dir / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                 "display_name": "CS2 research", "language": "python"}))
        for item in selected:
            path = ROOT / "notebooks" / names[item]
            notebook = nbformat.read(path, as_version=4)
            manager = KernelManager(kernel_name="cs2-research", kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
            client = NotebookClient(notebook, km=manager, timeout=None if item == "model" and train_model else 3600,
                  resources={"metadata": {"path": str(ROOT)}})
            try:
                client.execute()
            finally:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
                if client.kc is not None:
                    client.kc.stop_channels()
            notebook.metadata.kernelspec = {"display_name": "CS2 Analysis (Python 3.12)", "language": "python", "name": "cs2-analysis"}
            nbformat.validate(notebook)
            output = path
            if item == "model" and train_model:
                output = ROOT / "reports/part2_runs" / profile / path.name
                output.parent.mkdir(parents=True, exist_ok=True)
            nbformat.write(notebook, output)
            exporter = HTMLExporter(template_name="lab", exclude_input=True,
                        exclude_input_prompt=True, exclude_output_prompt=True)
            body, _ = exporter.from_notebook_node(notebook)
            if item == "eda":
                report_dir = ROOT / "reports/part1_eda"
            elif train_model:
                report_dir = output.parent
            else:
                report_dir = ROOT / "reports/part2_protocol_check"
            report_dir.mkdir(parents=True, exist_ok=True)
            dest = report_dir / (path.stem + ".html")
            dest.write_text(body, encoding="utf-8")
            print(f"Executed {output.relative_to(ROOT)}; exported {dest.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["all", "eda", "model"], default="all")
    parser.add_argument("--profile", choices=["debug", "smoke", "standard", "extended"], default="standard")
    parser.add_argument("--train-model", "--window-study", action="store_true",
                        help="explicitly run the selected Part II study profile, including its window study")
    args = parser.parse_args()
    execute(args.part, args.profile, args.train_model)
