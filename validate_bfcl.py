import json
import torch
import regex as re
import os
import requests
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import config  # Importing config to get the base model ID

# --- CONFIGURATION ---
# Path to your saved adapter (from train.py)
ADAPTER_PATH = f"{config.OUTPUT_DIR}/final"

# Path to your local BFCL file (Update this to your actual path)
# Start with 'simple' as it is the easiest for a 350M model.
BFCL_FILE_PATH = "BFCL_v3_simple.json" 
BFCL_URL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v3_simple.json"

def load_model():
    print(f"Loading Base Model: {config.MODEL_ID}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID, 
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    print(f"Loading Adapter: {ADAPTER_PATH}...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    return model, tokenizer

def format_bfcl_prompt(entry):
    """
    Recreates the exact training prompt structure using BFCL data.
    """
    # BFCL provides tools as a list of dicts. We format them like Glaive.
    tools_json = json.dumps(entry['function'], indent=2)
    
    system_text = (
        f"You are a helpful assistant with access to the following functions. "
        f"Use them if required - \n{tools_json}"
    )
    
    # The Exact Prompt Template used in Training
    prompt = (
        f"<|system|>\n{system_text}\n\n"
        f"INSTRUCTIONS: You are a function calling agent.\n"
        f"You must output a valid JSON object with 'name' and 'arguments'.\n"
        f"EXAMPLE:\n"
        f"User: What time is it in London?\n"
        f"Assistant: {{\"name\": \"get_time\", \"arguments\": {{\"location\": \"London\"}}}}\n"
        f"<|user|>\n{entry['question']}\n"
        f"<|assistant|>\n"
    )
    return prompt

def extract_json(text):
    """
    Uses the same robust extraction logic as the reward function.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return text

def download_bfcl_if_missing():
    if not os.path.exists(BFCL_FILE_PATH):
        print(f"BFCL file not found locally. Downloading from {BFCL_URL}...")
        try:
            response = requests.get(BFCL_URL)
            response.raise_for_status()
            with open(BFCL_FILE_PATH, 'wb') as f:
                f.write(response.content)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please download manually from: https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard")

def validate():
    # 0. Ensure Data Exists
    download_bfcl_if_missing()

    # 1. Setup
    model, tokenizer = load_model()
    model.eval() # crucial for inference
    
    # 2. Load Data
    print(f"Loading BFCL Data from {BFCL_FILE_PATH}...")
    try:
        with open(BFCL_FILE_PATH, 'r') as f:
            # Handle both JSON list and JSONL formats
            content = f.read().strip()
            if content.startswith("["):
                data = json.loads(content)
            else:
                data = [json.loads(line) for line in content.splitlines()]
    except FileNotFoundError:
        print(f"Error: Could not find {BFCL_FILE_PATH}. Please check the path.")
        return

    # 3. Inference Loop
    print(f"Running validation on first 10 examples...\n")
    
    passed = 0
    total = 50
    
    for i, entry in enumerate(data[:total]):
        prompt = format_bfcl_prompt(entry)
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=256, # Give it space
                temperature=0.1,    # Low temp for deterministic code
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
            
        full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract only the assistant's new response
        response = full_output.split("<|assistant|>")[-1].strip()
        cleaned_response = extract_json(response)
        
        # 4. Grading
        is_valid_json = False
        try:
            json.loads(cleaned_response)
            is_valid_json = True
        except:
            pass
            
        print(f"--- Test {i+1} ---")
        print(f"Question: {entry['question']}")
        print(f"Raw Output: {response}")
        print(f"Cleaned JSON: {cleaned_response}")
        print(f"Valid JSON? {'True' if is_valid_json else 'False'}")
        print("-" * 50)
        
        if is_valid_json:
            passed += 1

    print(f"\nFinal Score: {passed}/{total} ({passed/total*100}%) Syntax Accuracy")

if __name__ == "__main__":
    validate()