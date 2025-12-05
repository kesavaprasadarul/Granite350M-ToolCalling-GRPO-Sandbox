import json
import regex as re

def xml_count_reward(completions, **kwargs):
    """
    Penalizes the model if it uses the old Glaive <tool_code> tags.
    We want pure JSON or text+JSON.
    """
    rewards = []
    for completion in completions:
        if "<tool_code>" in completion:
            rewards.append(0.0) 
        else:
            rewards.append(0.1) 
    return rewards

def soft_format_reward(completions, **kwargs):
    """
    Gives partial credit for 'looking' like JSON. 
    Helps the model climb out of the 'Valley of Despair'.
    """
    rewards = []
    for c in completions:
        score = 0.0
        if "{" in c: score += 0.5
        if "}" in c: score += 0.5
        if '"name":' in c: score += 0.5
        if '"arguments":' in c: score += 0.5
        rewards.append(score)
    return rewards

def json_format_reward(completions, **kwargs):
    """
    The 'Forgiving' Parser.
    It scans the output for ANY valid JSON object.
    """
    rewards = []
    for completion in completions:
        # Look for the first { and the last } to handle nested structures
        # The re.DOTALL flag allows the dot to match newlines
        match = re.search(r"\{.*\}", completion, re.DOTALL)
        
        if match:
            json_str = match.group(0)
            try:
                json.loads(json_str)
                # BIG REWARD for successfully generating valid syntax
                rewards.append(5.0) 
            except:
                # Found braces but syntax was broken (e.g. trailing comma)
                rewards.append(0.5) 
        else:
            # No JSON found at all
            rewards.append(-1.0)
            
    return rewards

def exact_match_reward(completions, ground_truth, **kwargs):
    """
    Checks if the function name and arguments match the ground truth.
    """
    rewards = []
    for completion, truth in zip(completions, ground_truth):
        try:
            # Extract JSON from completion
            match = re.search(r"\{.*\}", completion, re.DOTALL)
            if not match:
                rewards.append(0.0)
                continue
                
            c_json = json.loads(match.group(0))
            t_json = json.loads(truth)
            
            # Grading Logic
            if c_json == t_json:
                rewards.append(8.0) # Jackpot
            elif c_json.get("name") == t_json.get("name"):
                rewards.append(1.0) # Got the function right
            else:
                rewards.append(0.0)
        except:
            rewards.append(0.0)
    return rewards