import sys
from pathlib import Path

# Make the cloud_inpaint package importable when running tests in place.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
