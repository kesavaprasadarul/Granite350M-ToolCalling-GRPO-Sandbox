import json

def find_valid_json(text):
    """
    Scans the string for the first valid JSON object.
    It iterates through every '{' and tries to decode.
    This is slower than regex but 100% robust against dirty data.
    """
    for i, char in enumerate(text):
        if char == '{':
            # Potential start of JSON
            # We try to parse substrings starting from here
            # To optimize, we can look for the matching closing brace, 
            # but brute forcing the parser is safer for malformed data.
            for j in range(len(text), i, -1):
                # Optimization: Skip if the substring doesn't end with '}'
                if text[j-1] != '}':
                    continue
                
                candidate = text[i:j]
                try:
                    # Attempt strict parsing
                    obj = json.loads(candidate)
                    return obj
                except json.JSONDecodeError:
                    # Try Python-style parsing (single quotes) common in Glaive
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
            # 1. Parsing User/Assistant split
            if "ASSISTANT:" not in chat:
                continue
                
            parts = chat.split("ASSISTANT:")
            user_part = parts[0].replace("USER:", "").strip()
            assistant_part = parts[1].strip()
            
            # 2. Robust JSON Extraction
            # We search the ENTIRE assistant part for any valid JSON blob.
            parsed = find_valid_json(assistant_part)
            
            if not parsed:
                continue

            # Standardize to strict JSON string
            clean_truth = json.dumps(parsed)
            
            # 3. Construct Prompt
            prompt = (
                f"<|system|>\n{system}\n\n"
                f"INSTRUCTIONS: You are a function calling agent.\n"
                f"You must output a valid JSON object with 'name' and 'arguments'.\n"
                f"EXAMPLE:\n"
                f"User: What time is it in London?\n"
                f"Assistant: {{\"name\": \"get_time\", \"arguments\": {{\"location\": \"London\"}}}}\n"
                f"<|user|>\n{user_part}\n"
                f"<|assistant|>\n"
            )
            
            prompts.append(prompt)
            ground_truths.append(clean_truth)
            kept += 1
            
        except Exception as e:
            print(f"Error processing row: {e}") # Uncomment if needed
            continue
            
    # This print will only show if cache is disabled!
    print(f"DEBUG: Data processing kept {kept}/{total} samples.")
    return {"prompt": prompts, "ground_truth": ground_truths}