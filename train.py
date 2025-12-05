from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig
import config
from data_prep import format_glaive
from rewards import (
    xml_count_reward, 
    json_format_reward, 
    soft_format_reward, 
    exact_match_reward
)
from utils import ClearCacheCallback

def main():
    print("Loading Dataset...")
    # Load raw dataset
    dataset = load_dataset(config.DATASET_ID, split="train").select(range(config.NUM_DATA_SAMPLES))
    
    print("Formatting Data (Cache Disabled)...")
    # CRITICAL CHANGE: load_from_cache_file=False ensures your print statements show up
    # and the new logic is actually applied.
    dataset = dataset.map(
        format_glaive, 
        batched=True, 
        batch_size=100, # Smaller batch size for better debugging visibility
        remove_columns=dataset.column_names,
        load_from_cache_file=False 
    )

    print(f"Starting Training with {len(dataset)} samples...")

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
        bf16=config.USE_BF16,
        dataloader_num_workers=0, 
        dataloader_pin_memory=False, 
        report_to="none"
    )

    trainer = GRPOTrainer(
        model=config.MODEL_ID,
        reward_funcs=[
            json_format_reward, 
            exact_match_reward, 
            xml_count_reward, 
            soft_format_reward
        ],
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        callbacks=[ClearCacheCallback()]
    )

    trainer.train()
    
    print("Saving Model...")
    trainer.save_model(f"{config.OUTPUT_DIR}/final")
    print("Done!")

if __name__ == "__main__":
    main()