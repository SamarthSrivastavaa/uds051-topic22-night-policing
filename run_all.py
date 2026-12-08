"""
run_all.py - regenerate the data, every figure and the console log.

    pip install -r requirements.txt
    python run_all.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, "t22_generate_data.py"], cwd=HERE, check=True)
os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
with open(os.path.join(HERE, "outputs", "console_output.txt"), "w") as log:
    subprocess.run([sys.executable, "t22_analysis.py"], cwd=HERE, check=True,
                   stdout=log, stderr=subprocess.STDOUT)
print("Done. Console log -> outputs/console_output.txt, charts -> figures/")
