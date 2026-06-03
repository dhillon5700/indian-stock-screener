"""Entry point — run: python run.py  or  streamlit run ui/app.py"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
APP = ROOT / "ui" / "app.py"

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(APP)], check=True)
