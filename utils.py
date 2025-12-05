import torch
import gc
from transformers import TrainerCallback

class ClearCacheCallback(TrainerCallback):
    """
    Forces garbage collection and VRAM clearing every few steps 
    to prevent memory fragmentation on Windows/RTX cards.
    """
    def on_step_end(self, args, state, control, **kwargs):
        # Clear every 10 steps. Adjust frequency if needed.
        if state.global_step % 10 == 0:
            torch.cuda.empty_cache()
            gc.collect()