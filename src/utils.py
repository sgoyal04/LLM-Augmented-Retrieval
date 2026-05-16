"""
Author: Sanika Goyal
Student id: 301608112

    This file contains utility function that can be used to read jsonl file and return a dictionary. 
    This is used in the preprocess_beir.py script to read the raw jsonl files and convert them to 
    json files that are compatible with the BEIR interface.
"""
import json

# Reads jsonl file and returns a dictionary.
def read_file(input_path, field_name):
    content = {}
    with open(input_path, "r", encoding="utf-8") as input_file:
        for line in input_file:
            item = json.loads(line)
            key = item.get("_id")
            val = item.get(field_name)
            content[key] = val            
    return content
