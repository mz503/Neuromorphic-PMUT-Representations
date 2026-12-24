"""Build the IEEE Sensors analysis exports in an existing checkout."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args],
                   cwd=ROOT, check=True)

if __name__ == "__main__":
    run("export_sensors_results.py")
    out = ROOT / "results/feedback_check"
    run("reproduce_feedback.py", "--output", str(out))
    table = "S13_recurrence-ablation.csv"
    shutil.copyfile(out/table, ROOT/"results/supplementary/tables"/table)
    run("plot_sensors_results.py")
    print("Results: results/ieee_sensors, results/feedback_check and figures/ieee_sensors.")

