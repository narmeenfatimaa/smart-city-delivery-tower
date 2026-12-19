"""Start the dashboard with the dark theme - no .streamlit folder needed:   python run_dashboard.py"""
import os
import subprocess
import sys

env = dict(os.environ,
           STREAMLIT_THEME_BASE="dark",
           STREAMLIT_THEME_PRIMARY_COLOR="#7c5cff",
           STREAMLIT_THEME_BACKGROUND_COLOR="#0b1020",
           STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR="#131a30",
           STREAMLIT_THEME_TEXT_COLOR="#e8ecf8")
subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py", *sys.argv[1:]], env=env)
