import sys
from pathlib import Path

# the synthetic race helpers live with the parity tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulator_parity"))
