import importlib.util

if importlib.util.find_spec("cupy"):
    from socd.simulator.cuda import CUDASimulator
else:
    from .simulator.cpu import batch_resp

from .loop import Loop

__all__ = ["Loop", "CUDASimulator" if "CUDASimulator" in globals() else "batch_resp"]
    
