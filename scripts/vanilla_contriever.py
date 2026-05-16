"""
Author: Sanika Goyal
Student id: 301608112
@Citation: 
Paper: BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models
BEIR GitHub: https://github.com/beir-cellar/beir?tab=readme-ov-file 
This script uses vanilla dataset and contriever to generate recall@3 and recall@10 scores.
@Credits: This code is adapted form the BEIR GitHub repository (examples to use their interface),
with modifications required to create chunks for embeddings and evaluate them.
"""

from beir import LoggingHandler
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval import models
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import sys, logging, os, json
from typing import List, Dict 
import numpy as np

# Add the project root directory to Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

from doc_level_contriever import aggregate_scores, mean_pooling

INPUT_DIR = "data/processed/beir/"
OUTPUT_DIR = "output/results/"

BEIR_DATASETS = [
    "arguana",
    "fiqa",
    "quora",
    "scidocs",
    "scifact"
]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_elements(corpus):
    titles = []
    texts = []

    for doc in corpus:
        titles.append(doc.get("title", ""))
        texts.append(doc.get("text", ""))

    return titles, texts

""" 
    Custom retriever class that inherits from the base retriever class provided by BEIR
    and implements encoding functions for queries and corpus here to create doc-level embeddings.

"""

class customContriever:
    def __init__(self, model_path=None, **kwargs):
        self.tokenizer = AutoTokenizer.from_pretrained('facebook/contriever')
        self.model = AutoModel.from_pretrained('facebook/contriever')
        self.model.to(device)

    # Helper function to create embeddings for a list of content (queries, titles, texts, or chunks)
    def create_embeddings(self, content, batch_size, element):
        content_embeddings = []

        for i in tqdm(range(0,len(content),batch_size), desc = f"Encoding {element}"):
            batch = content[i:i+batch_size]

            # tokenize the batch
            inputs = self.tokenizer(batch, padding=True, truncation=True, return_tensors='pt').to(device)

            # Compute token embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)

                # Mean pooling
                embeddings = mean_pooling(outputs[0], inputs['attention_mask'])
                # print(embeddings.shape)
                content_embeddings.append(embeddings.cpu())

        # print(len(content_embeddings) )
        content_embeddings = torch.cat(content_embeddings, dim=0)
        # print(content_embeddings.shape)
        return content_embeddings

    # For encoding queries, truncates the query to fit the model's max input length 
    # and creates embeddings using the create_embeddings helper function.
    def encode_queries(self, queries: List[str], batch_size: int, **kwargs) -> np.ndarray:
        query_embeddings = self.create_embeddings(queries, batch_size, "queries")
        return query_embeddings.detach().numpy()

    # For encoding the corpus, we will create separate embeddings for titles, texts,
    # chunks and synthetic queries, and then combine them to create doc-level embeddings. 
    def encode_corpus(self, corpus: List[Dict[str, str]], batch_size: int, **kwargs) -> np.ndarray:
        # print(corpus[0])
        titles, texts = get_elements(corpus)
        # title_embeddings = self.create_embeddings(titles, batch_size, "titles")
        text_embeddings = self.create_embeddings(texts, batch_size, "texts")

        # final_embedding = title_embeddings + text_embeddings
        final_embedding = text_embeddings.detach().numpy()
        return final_embedding


def main():

    #### Just some code to print debug information to stdout
    logging.basicConfig(format='%(asctime)s - %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        level=logging.INFO,
                        handlers=[LoggingHandler()])
    #### /print debug information to stdout

    # Create input and output directories if they don't exist
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Output path for the results
    output_path = os.path.join(OUTPUT_DIR, "vanilla_contriever.text")
    # Clear the output file if it already exists
    open(output_path, "w").close()

    for dataset in BEIR_DATASETS:
        logging.info(f"Evaluating dataset: {dataset}")
        # data_path = os.path.join(INPUT_DIR, dataset)
        # corpus, queries, qrels = GenericDataLoader(data_path).load(split="test") # or split = "train" or "dev"

        # Extract data from the vanilla chunked corpus, test file and  queries
        corpus_path = os.path.join( INPUT_DIR ,dataset,"chunks_vanilla.json")
        with open(corpus_path, "r", encoding="utf-8") as corpus_file:
            corpus = json.load(corpus_file)

        queries_path = os.path.join( INPUT_DIR ,dataset, "queries.json")
        with open(queries_path, "r", encoding="utf-8") as queries_file:
            queries = json.load(queries_file)

        qrels_path = os.path.join( INPUT_DIR ,dataset, "qrels.json")
        with open(qrels_path, "r", encoding="utf-8") as qrels_file:
            qrels = json.load(qrels_file)


        model = DRES(customContriever("facebook/contriever")) # Changed model to contriever
        retriever = EvaluateRetrieval(model, score_function="dot", k_values=[3, 10])

        #### Retrieve dense results (format of results is identical to qrels)
        results = retriever.retrieve(corpus, queries)

        # Aggregate scores to doc-level
        final_results = aggregate_scores(results)

        #### Evaluate retrieval using recall@k, ndcg@k, map@k ...
        logging.info("Retriever evaluation for k in: {}".format(retriever.k_values))
        ndcg, _map, recall, precision = retriever.evaluate(qrels, final_results, retriever.k_values)

        with open(output_path, "a", encoding="utf-8") as f:
            f.write(f"Dataset: {dataset}\n")
            f.write(f"Recall@3: {recall['Recall@3']:.4f}\n")
            f.write(f"Recall@10: {recall['Recall@10']:.4f}\n")
            f.write("\n")


if __name__ == "__main__":
    main()

