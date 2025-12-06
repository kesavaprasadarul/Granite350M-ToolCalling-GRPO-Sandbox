import json
import regex as re

def xml_count_reward(completions, **kwargs):
    rewards = []
    for completion in completions:
        # We now WANT <think> and <json> tags
        score = 0.0
        if "<think>" in completion and "</think>" in completion:
            score += 0.5
        if "<json>" in completion and "</json>" in completion:
            score += 0.5
        rewards.append(score)
    return rewards

def schema_penalty_reward(completions, **kwargs):
    """
    CRITICAL FIX: Penalizes the model if it hallucinates a JSON Schema 
    (e.g. "properties": {...}) instead of a Function Call.
    """
    rewards = []
    for completion in completions:
        # Check for keywords that only appear in Schemas, not Calls
        if '"properties":' in completion or '"type": "object"' in completion or '"required": [' in completion:
            rewards.append(-2.0) # Heavy Penalty
        else:
            rewards.append(0.0)
    return rewards

def json_format_reward(completions, **kwargs):
    rewards = []
    for completion in completions:
        # We specifically look for JSON inside the <json> tags if possible, 
        # otherwise fallback to finding the first brace.
        json_str = None
        if "<json>" in completion and "</json>" in completion:
            try:
                json_str = completion.split("<json>")[1].split("</json>")[0].strip()
            except:
                pass
        
        if not json_str:
            match = re.search(r"\{.*\}", completion, re.DOTALL)
            if match:
                json_str = match.group(0)

        if json_str:
            try:
                json.loads(json_str)
                rewards.append(2.0) 
            except:
                rewards.append(0.0) 
        else:
            rewards.append(-1.0)
            
    return rewards

def exact_match_reward(completions, ground_truth, **kwargs):
    rewards = []
    for completion, truth in zip(completions, ground_truth):
        try:
            # Extract JSON (Prioritize <json> tag content)
            json_str = None
            if "<json>" in completion:
                json_str = completion.split("<json>")[1].split("</json>")[0]
            else:
                match = re.search(r"\{.*\}", completion, re.DOTALL)
                if match: json_str = match.group(0)
            
            if not json_str:
                rewards.append(0.0)
                continue

            c_json = json.loads(json_str)
            t_json = json.loads(truth)
            
            # Logic: Function Name Match + Argument Overlap
            if c_json.get("name") == t_json.get("name"):
                score = 1.0
                # Check arguments
                c_args = c_json.get("arguments", {})
                t_args = t_json.get("arguments", {})
                
                # Jaccard Similarity for arguments (Partial Credit)
                common_keys = set(c_args.keys()) & set(t_args.keys())
                if len(t_args) > 0:
                    score += len(common_keys) / len(t_args) # +1.0 if all keys match
                
                # Bonus for exact value matches
                for k in common_keys:
                    if str(c_args[k]) == str(t_args[k]):
                        score += 0.5
                
                rewards.append(score)
            else:
                rewards.append(0.0)
        except:
            rewards.append(0.0)
    return rewards