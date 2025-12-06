import os
from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig
import config
from data_prep import format_glaive
from rewards import (
    xml_count_reward, 
    json_format_reward, 
    schema_penalty_reward, # <--- NEW
    exact_match_reward
)
from utils import ClearCacheCallback
from datetime import datetime

# Initialize WandB if requested
if config.REPORT_TO == "wandb":
    import wandb
    wandb.init(project=config.WANDB_PROJECT, name=f"r1-style-{datetime.now().strftime('%Y%m%d-%H%M%S')}")

def main():
    print("Loading Dataset...")
    dataset = load_dataset(config.DATASET_ID, split="train")
    
    if config.NUM_DATA_SAMPLES is not None:
        dataset = dataset.select(range(config.NUM_DATA_SAMPLES))
    
    print("Formatting Data (Cache Disabled)...")
    dataset = dataset.map(
        format_glaive, 
        batched=True, 
        batch_size=100, 
        remove_columns=dataset.column_names,
        load_from_cache_file=False 
    )

    peft_config = LoraConfig(
        r=16, 
        lora_alpha=32, 
        target_modules=["q_proj", "v_proj"], 
        task_type="CAUSAL_LM"
    )

    training_args = GRPOConfig(
        output_dir=config.OUTPUT_DIR,
        learning_rate=config.LEARNING_RATE,
        max_completion_length=config.MAX_COMPLETION_LENGTH,
        per_device_train_batch_size=config.PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION,
        num_generations=config.NUM_GENERATIONS,
        max_steps=config.MAX_STEPS,
        save_steps=config.SAVE_STEPS,
        save_total_limit=3,
        bf16=config.USE_BF16,
        dataloader_num_workers=0, 
        dataloader_pin_memory=False, 
        report_to=config.REPORT_TO,  # <--- Linked to Config
        logging_steps=config.LOGGING_STEPS
    )

    trainer = GRPOTrainer(
        model=config.MODEL_ID,
        reward_funcs=[
            json_format_reward, 
            exact_match_reward, 
            xml_count_reward, 
            schema_penalty_reward # <--- Added here
        ],
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        callbacks=[ClearCacheCallback()]
    )

    trainer.train()
    trainer.save_model(f"{config.OUTPUT_DIR}/final")
    print("Done! Check your WandB dashboard for graphs.")

if __name__ == "__main__":
    main()