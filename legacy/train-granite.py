import json
from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig
from transformers import AutoTokenizer
import re

# --- CONFIGURATION ---
MODEL_ID = "ibm-granite/granite-4.0-350m-base"
OUTPUT_DIR = "granite-glaive-tool-caller"

# --- 1. DATA PREP ---
def format_glaive(examples):
    prompts = []
    ground_truths = []
    
    # Debug counters
    kept = 0
    total = len(examples['system'])
    
    for system, chat in zip(examples['system'], examples['chat']):
        try:
            # 1. Extract the User Query
            # We look for the part between USER: and the first ASSISTANT:
            if "USER:" not in chat or "ASSISTANT:" not in chat:
                continue
                
            user_part = chat.split("USER:")[1].split("ASSISTANT:")[0].strip()
            
            # 2. Extract the Function Call (The Ground Truth)
            # We look for the *last* JSON-like structure or specific <functioncall> tags
            # Glaive v2 often uses: ASSISTANT: <functioncall> {"name": ...} 
            
            # Strategy: Regex to find the JSON object starting with { and ending with }
            # This is a simple regex for finding the main JSON block.
            json_match = re.search(r'\{.*\}', chat, re.DOTALL)
            
            if not json_match:
                continue
            
            potential_json = json_match.group(0)
            
            # 3. Validate it's actually JSON
            # This ensures we don't train on broken data
            parsed = json.loads(potential_json)
            
            # If we get here, it's valid data
            clean_truth = json.dumps(parsed) # Standardize formatting
            
            # Construct Prompt
            prompt = (
                f"<|system|>\n{system}\n\n"
                f"INSTRUCTIONS: You are a tool selection model. You must select the correct tool from the list above.\n"
                f"You must output a valid JSON object with the fields 'name' and 'arguments'.\n"
                f"Example Format: {{'name': 'tool_name', 'arguments': {{'arg': 'value'}}}}\n"
                f"<|user|>\n{user_part}\n"
                f"<|assistant|>\n"
            )
            
            prompts.append(prompt)
            ground_truths.append(clean_truth)
            kept += 1
            
        except Exception:
            # If anything fails (regex, json parse), skip silently
            continue
            
    # CRITICAL: Print how much data we actually kept
    print(f"DEBUG: Kept {kept} / {total} samples after filtering.")
    
    return {"prompt": prompts, "ground_truth": ground_truths}

# --- 2. REWARD FUNCTIONS ---

def xml_count_reward(completions, **kwargs):
    # We actually want to NEGATIVELY reward XML tags if we want pure JSON
    # Or positively reward them if you WANT the <tool_code> format.
    # Let's stick to PURE JSON for Granite (easier for small models).
    rewards = []
    for completion in completions:
        if "<tool_code>" in completion:
            rewards.append(0.0) # Penalty for using Glaive's native tags
        else:
            rewards.append(0.1) # Small bonus for clean output
    return rewards

def json_format_reward(completions, **kwargs):
    rewards = []
    for completion in completions:
        try:
            json.loads(completion)
            rewards.append(5.0) # Massive reward for valid syntax
        except:
            rewards.append(-1.0) # Small punishment for failure
    return rewards

def soft_format_reward(completions, **kwargs):
    rewards = []
    for c in completions:
        score = 0.0
        if "{" in c: score += 0.5
        if "}" in c: score += 0.5
        if '"name":' in c: score += 0.5
        rewards.append(score)
    return rewards

def exact_match_reward(completions, ground_truth, **kwargs):
    rewards = []
    for completion, truth in zip(completions, ground_truth):
        try:
            c_json = json.loads(completion)
            t_json = json.loads(truth)
            if c_json == t_json:
                rewards.append(8.0) # Huge reward for perfection
            elif c_json.get("name") == t_json.get("name"):
                rewards.append(0.5) # Partial credit for right function
            else:
                rewards.append(0.0)
        except:
            rewards.append(0.0)
    return rewards

# --- 3. RUNNER ---
def main():
    # Load only 1000 examples for speed
    dataset = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    dataset = dataset.map(format_glaive, batched=True, batch_size=1000, remove_columns=dataset.column_names)

    peft_config = LoraConfig(
        r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    )

    training_args = GRPOConfig(
        output_dir=OUTPUT_DIR,
        learning_rate=2e-5,
        max_completion_length=512,
        per_device_train_batch_size=2, # Keep low for local
        gradient_accumulation_steps=4,
        num_generations=8, # GRPO needs to generate multiple attempts to compare
        max_steps=200, 
        bf16=True,
    )

    trainer = GRPOTrainer(
        model=MODEL_ID,
        reward_funcs=[json_format_reward, exact_match_reward, xml_count_reward, soft_format_reward],
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(f"{OUTPUT_DIR}/final")
    print("Training Complete.")

if __name__ == "__main__":
    main()