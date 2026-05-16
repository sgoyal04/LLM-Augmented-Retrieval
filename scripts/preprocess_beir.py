"""
Author: Sanika Goyal
Student id: 301608112
    Run this script to create queries.json as required for BEIR interface.
    This script will create three types of files for each dataset:
    - queries.json : a dictionary with key = query id and value = query
    - qrels.json : a dictionary with key = query id and value = dictionary of doc id : score
    - corpus.json : a dictionary with key = doc id and value = dictionary 
"""
import os
import json
import sys

# Add the project root directory to Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

from src.utils import read_file

INPUT_DIR = "data/raw/beir/"
OUTPUT_DIR = "data/processed/beir/"


BEIR_DATASETS = [
    "arguana",
    "fiqa",
    # "quora",  # This dataset is not included in doc-level evaluation as it was huge and we had limited compute resources, so we focused on the other 4 datasets for doc-level evaluation.
    "scidocs",
    "scifact"
]

def process_queries():
    for dataset in BEIR_DATASETS:
        input_path = os.path.join(INPUT_DIR, dataset, "queries.jsonl")
        output_path = os.path.join(OUTPUT_DIR, dataset, "queries.json")
        
        queries = read_file(input_path, "text")
        
        os.makedirs(os.path.dirname(output_path),exist_ok=True)
        
        print(f"[Processing queries.jsonl of ] {dataset}")
        
        with open(output_path,"w", encoding="utf-8") as f:
            json.dump(queries,f,indent=2)
            
        print(f"[Saved processed/beir/{dataset}/queries.json]")

def process_qrels():
    for dataset in BEIR_DATASETS:
        input_path = os.path.join(INPUT_DIR, dataset, "qrels", "test.tsv")
        output_path = os.path.join(OUTPUT_DIR, dataset, "qrels.json")
        
        qrels = {}
        with open(input_path, "r", encoding="utf-8") as f:
            # Skip header line
            next(f)
            for line in f:
                query_id, corpus_id, score = line.strip().split("\t")
                
                if query_id not in qrels:
                    qrels[query_id] = {}
                
                # BEIR scores are usually integers in qrels
                qrels[query_id][corpus_id] = int(score)
        
        os.makedirs(os.path.dirname(output_path),exist_ok=True)
        
        print(f"[Processing qrels/test.tsv of ] {dataset}")
        
        with open(output_path,"w", encoding="utf-8") as f:
            json.dump(qrels, f, indent=2)
        
        print(f"[Saved processed/beir/{dataset}/qrels.json]")
        
def process_corpus():
    input_dir = "data/processed/beir/"
    
    for dataset in BEIR_DATASETS:
        chunk_path = os.path.join(input_dir, dataset, "chunks.json")
        num_chunk_path = os.path.join(input_dir, dataset, "num_chunks.json")
        titles_path = os.path.join(input_dir, dataset,"synthetic", "titles.jsonl")
        queries_path = os.path.join(input_dir, dataset, "synthetic", "queries.jsonl")
        
        corpus_path = os.path.join(OUTPUT_DIR, dataset, "corpus.json")
        os.makedirs(os.path.dirname(corpus_path), exist_ok=True)

        with open(num_chunk_path, "r", encoding="utf-8") as num_chunk_file:
            num_chunks = json.load(num_chunk_file)
        with open(chunk_path, "r", encoding="utf-8") as chunk_file:
            chunks = json.load(chunk_file)    
            
        titles = read_file(titles_path, "title")
        queries = read_file(queries_path, "queries")
        
        docs = create_doc_level_corpus(chunks,num_chunks,titles,queries)

        print(f"[Processing] {dataset}")
        
        with open(corpus_path, "w", encoding="utf-8") as f:
            json.dump(docs,f, indent=4)
        
        print(f"[Saved] {corpus_path} ({len(docs)} docs)")
        
        
def create_doc_level_corpus(chunks,num_chunks,titles,queries):
    doc_ids = num_chunks.keys()
    
    for doc_id in doc_ids:
        doc_queries = queries.pop(doc_id)
        doc_title = titles.pop(doc_id)
        num = num_chunks.get(doc_id)
        
        for i in range(num):
            chunk_id = f"{doc_id}_chunk{i}"
            value = chunks.get(chunk_id)
            value["title"] = doc_title
            value["queries"] = doc_queries
            chunks.update({chunk_id:value})
            
    return chunks

def main():
    process_queries()
    process_qrels()
    process_corpus()
    
if __name__ == "__main__":
    main()
