from pathlib import Path
import sys


_SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if _SRC_ROOT.exists() and str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from frp_mlde.visualization.style import set_global_plot_style

__all__ = ["set_global_plot_style"]
