"""
Main entrypoint script to launch the Flood Simulator & Safe Evacuation Route Planner.
"""
import os
import subprocess
import sys
from pathlib import Path


def main():
    pbl_dir = Path(__file__).resolve().parent
    app_file = pbl_dir / "app.py"
    
    print("=" * 60)
    print("Launching Flood Scenario Simulator & Evacuation Planner")
    print(f"Directory: {pbl_dir}")
    print(f"App: {app_file}")
    print("=" * 60)
    
    # Launch Streamlit app
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port=8501", "--server.headless=false"]
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nSimulator stopped by user.")


if __name__ == "__main__":
    main()
