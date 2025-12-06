import torch
import gc
import wandb
from transformers import TrainerCallback

class ClearCacheCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            torch.cuda.empty_cache()
            gc.collect()

class WandbLogCallback(TrainerCallback):
    """
    Logs sample completions to WandB Table for visual inspection.
    """
    def __init__(self, trainer, num_samples=2):
        self.trainer = trainer
        self.num_samples = num_samples
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        # Only run if wandb is active
        if not wandb.run:
            return

        # We can't easily grab the current batch's generations from the callback hook
        # without hacking the trainer. Instead, we just log the scalar metrics directly.
        # TRL's GRPOTrainer automatically logs 'completions' text if configured,
        # but we can enhance it here if needed.
        
        # For now, just ensuring custom metrics are flushed
        pass