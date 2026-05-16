import os
from beir import util

BEIR_DATASETS = [
    "arguana",
    "fiqa",
    "quora",
    "scidocs",
    "scifact"   
]

BASE_DIR = "../data/raw/beir"


def main():
    os.makedirs(BASE_DIR, exist_ok=True)

    for dataset in BEIR_DATASETS:
        print(f"Downloading {dataset}...")

        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"

        util.download_and_unzip(url, BASE_DIR)

        print(f"{dataset} downloaded")


if __name__ == "__main__":
    main()