"""
Original Author: Chen Wang
Author Student id: 301417186
Original code: This script created document chunking and stored the flatten version of chunked docs in dataset_chunks.json.
Edited by: Sanika Goyal
Editor Student id: 301608112
Description of edit: Changed data structure and file structure of dataset/chunks.json to be compatible with BEIR interface 
and stored meta data for the number of chunks for each document in a separate file (dataset_num_chunks.json). 
Addionally, created a separate file (dataset/chunks_vanilla.json) to store the chunked documents (with doc_id_chunk_id, title and text fields)
to be used for vanilla contriever evaluation.
This is required to create baseline and doc-level embeddings and evaluate them using the BEIR interface.

    Run this script to create document chunks. 
    This script will create two types of output files 
        - dataset/chunks.json : doc_id_chunk_id, text and chunks
        - dataset/num_chunks.json : doc_id : number of chunks
        - dataset/chunks_vanilla.json : doc_id_chunk_id, title and text (same format as original corpus, but with chunked text instead of full text)
"""
# TODO: Chunk size
import os
import sys
import argparse
import json

# Add the project root directory to Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

INPUT_DIR = "data/raw/beir/"
OUT_DIR = "data/processed/beir/"

BEIR_DATASETS = [
    "arguana",
    "fiqa",
    "quora",
    "scidocs",
    "scifact"
]

def chunk_docs(path, chunk_size, overlap):
    # chunked = []
    chunked_doc_level = {}
    chunked_vanilla = {}
    num_chunks = {}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            doc_id = doc.get("_id")
            title = doc.get("title", "")
            text = doc.get("text")

            chunks = simple_chunk_text(text, chunk_size, overlap)
            
            num_chunks[doc_id] = len(chunks)
            
            for i in range(len(chunks)):
                chunk_id = f"{doc_id}_chunk{i}"
                
                chunked_doc_level[chunk_id] = {
                    "text" : chunks[i],
                    "chunks" : chunks
                }
                chunked_vanilla[chunk_id] = {
                    "title" : title,
                    "text" : chunks[i]
                }
            
    return num_chunks, chunked_doc_level, chunked_vanilla

def simple_chunk_text(text, chunk_size=64, overlap=10):
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))

        if end == len(words):
            break

        start += chunk_size - overlap

    return chunks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--overlap", type=int, default=10)
    args = parser.parse_args()
    
    for dataset in BEIR_DATASETS:
        
        input_path = os.path.join(INPUT_DIR, dataset, "corpus.jsonl")
        print(f"[Processing] {input_path}")

        num_chunks, chunked_doc_level, chunked_vanilla = chunk_docs(input_path, chunk_size=args.chunk_size, overlap=args.overlap)

        out_path_chunked_doc_level = os.path.join(OUT_DIR, dataset, "chunks.json")
        out_path_num_chunks = os.path.join(OUT_DIR, dataset, "num_chunks.json")
        out_path_chunked_vanilla = os.path.join(OUT_DIR, dataset, "chunks_vanilla.json")

        os.makedirs(os.path.dirname(out_path_chunked_doc_level), exist_ok=True)
        # os.makedirs(os.path.dirname(out_path_num_chunks), exist_ok=True)
        
        with open(out_path_chunked_doc_level, "w", encoding="utf-8") as f:
            json.dump(chunked_doc_level, f, indent=4)
        with open(out_path_num_chunks, "w", encoding="utf-8") as f:
             json.dump(num_chunks, f, indent=4)
        with open(out_path_chunked_vanilla, "w", encoding="utf-8") as f:
            json.dump(chunked_vanilla, f, indent=4)

        print(f"[Saved] {out_path_chunked_doc_level} ({len(chunked_doc_level)} chunks)")
        print(f"[Saved] {out_path_num_chunks} (number of chunks for each document)")
        print(f"[Saved] {out_path_chunked_vanilla} ({len(chunked_vanilla)} chunks)")

if __name__ == "__main__":
    main()
