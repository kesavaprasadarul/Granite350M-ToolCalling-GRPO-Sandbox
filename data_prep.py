import json

def find_valid_json(text):
    """
    Scans the string for the first valid JSON object.
    It iterates through every '{' and tries to decode.
    """
    for i, char in enumerate(text):
        if char == '{':
            for j in range(len(text), i, -1):
                if text[j-1] != '}':
                    continue
                candidate = text[i:j]
                try:
                    obj = json.loads(candidate)
                    return obj
                except json.JSONDecodeError:
                    try:
                        import ast
                        obj = ast.literal_eval(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except:
                        pass
    return None

def format_glaive(examples):
    prompts = []
    ground_truths = []
    
    kept = 0
    total = len(examples['system'])
    
    for system, chat in zip(examples['system'], examples['chat']):
        try:
            if "ASSISTANT:" not in chat:
                continue
                
            parts = chat.split("ASSISTANT:")
            user_part = parts[0].replace("USER:", "").strip()
            assistant_part = parts[1].strip()
            
            # Extract Ground Truth JSON
            parsed = find_valid_json(assistant_part)
            if not parsed:
                continue

            clean_truth = json.dumps(parsed)
            
            # --- R1-STYLE PROMPT ---
            # We explicitly ask for a <think> block before the JSON.
            # This forces the model to generate its own synthetic reasoning data during training.
            prompt = (
                f"<|system|>\n{system}\n\n"
                f"INSTRUCTIONS: You are a function calling agent.\n"
                f"1. FIRST, think step-by-step about the user's request and the available tools in a <think> block.\n"
                f"2. THEN, output the tool call in a valid JSON object wrapped in <json> tags.\n"
                f"Format:\n"
                f"<think>\n"
                f"Identify the user intent... Check for required arguments... Verify units...\n"
                f"</think>\n"
                f"<json>\n"
                f"{{...}}\n"
                f"</json>\n"
                f"<|user|>\n{user_part}\n"
                f"<|assistant|>\n"
            )
            
            prompts.append(prompt)
            ground_truths.append(clean_truth)
            kept += 1
            
        except Exception as e:
            continue
            
    print(f"DEBUG: Data processing kept {kept}/{total} samples.")
    return {"prompt": prompts, "ground_truth": ground_truths}