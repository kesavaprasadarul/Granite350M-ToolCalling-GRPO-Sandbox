import json
import torch
import regex as re
import os
import requests
import ast
import math
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import config  # Importing config to get the base model ID

# --- CONFIGURATION ---
ADAPTER_PATH = f"{config.OUTPUT_DIR}/final"

# Data Paths
BFCL_QUESTION_FILE = "BFCL_v3_simple.json"
BFCL_ANSWER_FILE = "BFCL_v3_simple_answers.json"
BFCL_QUESTION_URL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v3_simple.json"
BFCL_ANSWER_URL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/possible_answer/BFCL_v3_simple.json"

# Evaluation Settings
NUM_SAMPLES = 1000   # Increased to 1000 for better statistical significance
BATCH_SIZE = 32      # Process 32 questions at once (Fast on RTX 4070)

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
    
    # Crucial for Batched Inference: Set Padding Token
    tokenizer.padding_side = "left" # Generation requires left padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    return model, tokenizer

def format_bfcl_prompt(entry):
    # Extract raw question
    raw_question = entry['question']
    if isinstance(raw_question, list):
        try:
            question_text = raw_question[0][0]['content']
        except:
            question_text = str(raw_question)
    else:
        question_text = raw_question

    tools_json = json.dumps(entry['function'], indent=2)
    
    # IMPROVED PROMPT: Explicitly asking for units/types
    prompt = (
        f"<|system|>\n"
        f"You are a helpful assistant with access to the following functions. "
        f"Use them if required - \n{tools_json}\n\n"
        f"INSTRUCTIONS: You are a function calling agent.\n"
        f"1. You must output a valid JSON object with 'name' and 'arguments'.\n"
        f"2. Pay close attention to units (e.g., 'inches', 'kg') and types if mentioned in the user query.\n"
        f"EXAMPLE:\n"
        f"User: What time is it in London?\n"
        f"Assistant: {{\"name\": \"get_time\", \"arguments\": {{\"location\": \"London\"}}}}\n"
        f"<|user|>\n{question_text}\n"
        f"<|assistant|>\n"
    )
    return prompt

def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return text

def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        try:
            response = requests.get(url)
            response.raise_for_status()
            with open(filename, 'wb') as f:
                f.write(response.content)
            print("Done.")
        except Exception as e:
            print(f"Error downloading {filename}: {e}")

def load_json_file(filename):
    with open(filename, 'r') as f:
        content = f.read().strip()
        if content.startswith("["):
            return json.loads(content)
        else:
            return [json.loads(line) for line in content.splitlines()]

def normalize_value(val):
    """
    Helper to normalize numbers (10 -> 10.0) and collections for comparison
    """
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, (list, tuple)):
        # Recursively normalize lists/tuples
        return [normalize_value(x) for x in val]
    return str(val).strip()

def check_correctness(model_json, possible_answers):
    try:
        model_dict = json.loads(model_json)
        model_name = model_dict.get("name")
        model_args = model_dict.get("arguments", {})
        
        # Check for Schema Hallucination (Artifact of base model)
        if "properties" in model_args and "type" in model_args:
             return False, f"Model generated a Schema definition instead of values."
             
    except:
        return False, "Invalid JSON"

    if not isinstance(possible_answers, list):
        possible_answers = [possible_answers]

    # Collect valid function names from ground truth for better error messages
    valid_function_names = []
    
    for truth_str in possible_answers:
        try:
            # Handle Structured Ground Truth (New BFCL format)
            if isinstance(truth_str, dict):
                gt_call = truth_str
                valid_function_names.extend(gt_call.keys())
                
                if model_name not in gt_call:
                    continue
                
                expected_args = gt_call[model_name]
                is_match = True
                mismatch_reason = ""
                
                for arg, valid_values in expected_args.items():
                    model_val = model_args.get(arg)
                    # Handle implicit default (empty string allowed in GT)
                    if model_val is None and "" in valid_values:
                        model_val = ""
                    
                    # Normalize for comparison (Float/Int/List handling)
                    norm_model = normalize_value(model_val)
                    
                    val_match = False
                    for v in valid_values:
                        norm_v = normalize_value(v)
                        # Direct comparison or nested list comparison
                        if norm_model == norm_v:
                            val_match = True
                            break
                        
                        # Special case: Lists might be wrapped differently in BFCL
                        # e.g. Truth: [[1,2]] vs Model: [1,2] - BFCL sometimes wraps array args in another array
                        if isinstance(norm_v, list) and len(norm_v) == 1 and isinstance(norm_v[0], list):
                             if norm_model == norm_v[0]:
                                 val_match = True
                                 break

                    if not val_match:
                        is_match = False
                        mismatch_reason = f"Arg '{arg}': Model '{model_val}' not in {valid_values}"
                        break
                
                if is_match:
                    return True, "Match found (Structured)"
                else:
                    # Keep reason from the last attempt if no other match works
                    last_reason = mismatch_reason

            # Handle Legacy String Ground Truth
            elif isinstance(truth_str, str):
                tree = ast.parse(truth_str)
                call = tree.body[0].value
                truth_name = call.func.id
                valid_function_names.append(truth_name)
                truth_args = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
                
                if model_name == truth_name:
                    # Basic comparison, usually less used in V3
                    if model_args == truth_args:
                        return True, f"Match found (String)"
                
        except Exception as e:
            continue
            
    # Refined Error Messaging
    if model_name not in valid_function_names:
        return False, f"Wrong Function Name. Expected one of {list(set(valid_function_names))}, got '{model_name}'"
        
    return False, f"Mismatch. {locals().get('last_reason', '')}"

def validate():
    # 1. Download Data
    download_file(BFCL_QUESTION_URL, BFCL_QUESTION_FILE)
    download_file(BFCL_ANSWER_URL, BFCL_ANSWER_FILE)

    # 2. Setup Model
    model, tokenizer = load_model()
    model.eval()
    
    # 3. Load & Merge Data
    print("Loading datasets...")
    try:
        questions = load_json_file(BFCL_QUESTION_FILE)
        answers = load_json_file(BFCL_ANSWER_FILE)
        
        # Auto-detect key
        sample = answers[0]
        answer_key = "possible_answer"
        if "ground_truth" in sample: answer_key = "ground_truth"
        elif "answer" in sample: answer_key = "answer"
        
        answer_map = {str(item['id']): item[answer_key] for item in answers}
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"Running validation on first {NUM_SAMPLES} examples (Batch Size: {BATCH_SIZE})...")
    
    passed_syntax = 0
    passed_correctness = 0
    dataset_slice = questions[:NUM_SAMPLES]
    
    # 4. Batch Processing Loop
    for i in tqdm(range(0, len(dataset_slice), BATCH_SIZE)):
        batch_entries = dataset_slice[i : i + BATCH_SIZE]
        
        # Prepare Batch Prompts
        batch_prompts = [format_bfcl_prompt(entry) for entry in batch_entries]
        
        # Tokenize Batch (with left padding)
        inputs = tokenizer(
            batch_prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True
        ).to(model.device)
        
        # Generate Batch
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=256, 
                temperature=0.1,
                do_sample=False, # Greedy for validation is usually better/faster
                pad_token_id=tokenizer.pad_token_id
            )
            
        # Decode and Grade Batch
        decoded_outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        for j, full_output in enumerate(decoded_outputs):
            entry = batch_entries[j]
            entry_id = str(entry['id'])
            ground_truths = answer_map.get(entry_id, [])
            
            # Extract Response
            response = full_output.split("<|assistant|>")[-1].strip()
            cleaned_response = extract_json(response)
            
            # Grade Syntax
            is_valid_json = False
            try:
                json.loads(cleaned_response)
                is_valid_json = True
                passed_syntax += 1
            except:
                pass
            
            # Grade Correctness
            is_correct, reason = check_correctness(cleaned_response, ground_truths)
            if is_correct:
                passed_correctness += 1
                
            # Optional: Print only failures to keep log clean
            if not is_correct:
                print(f"\n[FAIL] Test {entry_id}")
                print(f"Q: {entry['question']}")
                print(f"Model: {cleaned_response}")
                print(f"Reason: {reason}")
                print(f"Truth: {ground_truths}")

    print(f"\n{'='*30}")
    print(f"Final Results ({NUM_SAMPLES} samples)")
    print(f"{'='*30}")
    print(f"Syntax Score:   {passed_syntax}/{NUM_SAMPLES} ({passed_syntax/NUM_SAMPLES*100:.1f}%)")
    print(f"Accuracy Score: {passed_correctness}/{NUM_SAMPLES} ({passed_correctness/NUM_SAMPLES*100:.1f}%)")

if __name__ == "__main__":
    validate()