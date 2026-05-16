"""
Author: Sanika Goyal
Student id: 301608112
@Citation: 
Paper: BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models
BEIR GitHub: https://github.com/beir-cellar/beir?tab=readme-ov-file 
This script creates doc-level embeddings using the contriever model to generate recall@3 and recall@10 scores.
@Credits: This code is adapted form the BEIR GitHub repository (examples to use their interface),
with modifications required to create doc-level embeddings and evaluate them.
"""

from beir import LoggingHandler
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval import models
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import sys, logging, os, json
from typing import List, Dict # Import List and Dict from typing
import numpy as np

# Add the project root directory to Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJECT_ROOT)

INPUT_DIR = "data/processed/beir/"
OUTPUT_DIR = "output/results/"

BEIR_DATASETS = [
    "arguana",
    "fiqa",
    # "quora",  # This dataset is not included in doc-level evaluation as it was huge and we had limited compute resources,
                # so we focused on the other 4 datasets for doc-level evaluation.
    "scidocs",
    "scifact"
]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Mean pooling
def mean_pooling(token_embeddings, mask):
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
    sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
    return sentence_embeddings

# Returns all the components of the corpus as separate lists (titles, texts, chunks, queries)
def get_corpus_elements(corpus):
    titles = []
    texts = []
    chunks = []
    queries = []
    for item in corpus:
        # print(item)
        titles.append(item.get("title"))
        texts.append(item.get("text"))
        chunks.append(item.get("chunks"))
        queries.append(item.get("queries"))

    # print(chunks[0])
    return titles,texts,chunks,queries

# Function to aggregate chunk-level scores to doc-level scores by taking the max score for each document
def aggregate_scores(results: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    aggregated_results = {}

    for query_id, doc_scores in results.items():
        aggregated_results[query_id] = {}
        for doc_chunk_id, score in doc_scores.items():

            # Extract doc_id
            parent_doc_id = doc_chunk_id.split('_')[0]

            if parent_doc_id not in aggregated_results[query_id]:
                aggregated_results[query_id][parent_doc_id] = score
            else:
                # Take the max score for the document
                aggregated_results[query_id][parent_doc_id] = max(aggregated_results[query_id][parent_doc_id], score)

    return aggregated_results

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

    # Helper function to create average embeddings for chunks and synthetic queries 
    # (since they are lists of strings for each document)
    def create_average_embeddings(self, content, batch_size, element):
        embeddings = []

        # flatten the 2d list
        all_content = [c for doc in content for c in doc]
        num_elements = [len(doc) for doc in content]

        # print(len(content))
        # print(len(all_content))
        # print(len(num_elements)==len(content))

        # Create embeddings for each chunk
        all_content_embeddings = self.create_embeddings(all_content, batch_size, element)

        # Construct average chunk embeddings
        current_idx = 0
        for count in num_elements:
            if count > 0:
                emb = all_content_embeddings[current_idx:current_idx+count].mean(dim=0)
                embeddings.append(emb)
                current_idx += count

        embeddings = torch.stack(embeddings, dim=0)
        print(embeddings.shape)
        return embeddings

    # For encoding queries, truncates the query to fit the model's max input length 
    # and creates embeddings using the create_embeddings helper function.
    def encode_queries(self, queries: List[str], batch_size: int, **kwargs) -> np.ndarray:
        query_embeddings = self.create_embeddings(queries, batch_size, "queries")
        return query_embeddings.detach().numpy()

    # For encoding the corpus, we will create separate embeddings for titles, texts,
    # chunks and synthetic queries, and then combine them to create doc-level embeddings. 
    def encode_corpus(self, corpus: List[Dict[str, str]], batch_size: int, **kwargs) -> np.ndarray:
        # print(corpus[0])
        titles, texts, chunks, queries = get_corpus_elements(corpus)
        title_embeddings = self.create_embeddings(titles, batch_size, "synthetic titles")
        text_embeddings = self.create_embeddings(texts, batch_size, "texts")
        chunk_embeddings = self.create_average_embeddings(chunks, batch_size, "chunk")
        query_embeddings = self.create_average_embeddings(queries, batch_size, "synthetic queries")

        # Create Doc_level_embeddings
        doc_level_embeddings = text_embeddings + (1.0 * query_embeddings) + (0.5 * title_embeddings) + (0.1 * chunk_embeddings)
        final_embedding = doc_level_embeddings.detach().numpy()

        return final_embedding
       


def main():

    #### Just some code to print debug information to stdout
    logging.basicConfig(format='%(asctime)s - %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        level=logging.INFO,
                        handlers=[LoggingHandler()])
    
    # Create input and output directories if they don't exist
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Output path for the results
    output_path = os.path.join(OUTPUT_DIR, "doc_level_contriever.text")

    # Clear the output file if it already exists
    open(output_path, "w").close()
    
    for dataset in BEIR_DATASETS:

        # Extract data from the doc-level corpus, test file and  queries
        corpus_path = os.path.join( INPUT_DIR ,dataset,"corpus.json")
        with open(corpus_path, "r", encoding="utf-8") as corpus_file:
            corpus = json.load(corpus_file)

        queries_path = os.path.join( INPUT_DIR ,dataset, "queries.json")
        with open(queries_path, "r", encoding="utf-8") as queries_file:
            queries = json.load(queries_file)

        qrels_path = os.path.join( INPUT_DIR ,dataset, "qrels.json")
        with open(qrels_path, "r", encoding="utf-8") as qrels_file:
            qrels = json.load(qrels_file)

        # Initialize the retriever
        model = DRES(customContriever(model_path="facebook/contriever"))
        retriever = EvaluateRetrieval(model, score_function="dot")

        # Results are currently at the chunk level, we will need to aggregate them to get doc-level scores
        results = retriever.retrieve(corpus, queries) 

        # Aggregate scores to doc-level
        final_results = aggregate_scores(results)

        logging.info(f"Evaluating dataset: {dataset}")
        logging.info("Retriever evaluation for k in: {}".format(retriever.k_values))
        ndcg, _map, recall, precision = retriever.evaluate(qrels, final_results, retriever.k_values)

        # Save the results to the output file
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(f"Dataset: {dataset}\n")
            f.write(f"Recall@3: {recall['Recall@3']:.4f}\n")
            f.write(f"Recall@10: {recall['Recall@10']:.4f}\n")
            f.write("\n")

if __name__ == "__main__":
    main()
