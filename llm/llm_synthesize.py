from ollama import chat, ChatResponse
import os, json, argparse

def synthesize_title(doc):
    title, text = doc.get("title", ""), doc.get("text", "")[:1500]
    if title != "":
        return title
    response: ChatResponse = chat(
        model="llama3.1",
        messages=[
            {
                'role': 'user',
                'content': f"""
                    I will give you an article below. Create a title for the below article.
                    This is the article: {text}
                    Only provide the title without any additional text.
                    Don't write empty title.
                    """,
            }
        ]
    )

    return response.message.content.strip().strip('"').strip("'")

def synthesize_queries(doc):
    text = doc.get("text", "")[:1500]
    response: ChatResponse = chat(
        model="llama3.1",
        messages=[
            {
                'role': 'user',
                'content': f"""
                    I will give you an article below. 
                    What are some search queries or questions that are relevant for this article or this article can answer?
                    Separate each query in a new line.
                    This is the article: {text}
                    Only provide the user queries without any additional text. Don't write empty queries.
                    """,
            }
        ]
    )

    return response.message.content.strip().split("\n")


def synthesize_title_for_dataset(input_path, output_path, start_index=None, end_index=None):
    with open(input_path, "r", encoding="utf-8") as infile, \
         open(output_path, "a", encoding="utf-8") as outfile:

        for i, line in enumerate(infile):
            if start_index is not None and i < start_index:
                continue
            if end_index is not None and i >= end_index:
                break

            doc = json.loads(line)
            doc_id = doc["_id"]
            title = synthesize_title(doc)

            out_entry = {
                "_id": doc_id,
                "title": title
            }
            outfile.write(json.dumps(out_entry) + "\n")

def synthesize_queries_for_dataset(input_path, output_path, start_index=None, end_index=None):
    with open(input_path, "r", encoding="utf-8") as infile, \
         open(output_path, "a", encoding="utf-8") as outfile:

        for i, line in enumerate(infile):
            if start_index is not None and i < start_index:
                continue
            if end_index is not None and i >= end_index:
                break

            doc = json.loads(line)
            doc_id = doc["_id"]
            queries = synthesize_queries(doc)

            queries = [query.strip() for query in queries if query.strip()][:10]
            out_entry = {
                "_id": doc_id,
                "queries": queries
            }
            outfile.write(json.dumps(out_entry) + "\n")


def test_title():
    doc = {"_id": "test-environment-assgbatj-pro04b", 
           "title": "animals science science general ban animal testing junior", 
           "text": "The decision to test is not based upon the capacity to suffer. But it should be remembered that the individual being tested would not be the only one who suffers, for the intellectually disabled we must remember their families would suffer as well.", 
           "metadata": {}}
    title = synthesize_title(doc)
    print("Title:", title)

def test_queries():
    doc = {"_id": "test-environment-assgbatj-pro04b", 
           "title": "animals science science general ban animal testing junior", 
           "text": "The decision to test is not based upon the capacity to suffer. But it should be remembered that the individual being tested would not be the only one who suffers, for the intellectually disabled we must remember their families would suffer as well.", 
           "metadata": {}}
    queries = synthesize_queries(doc)
    for query in queries:
        print("Query:", query)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("mode", choices=["title", "queries"])
    parser.add_argument("--start_index", type=int, default=None)
    parser.add_argument("--end_index", type=int, default=None)
    args = parser.parse_args()

    input_path = os.path.join('data', 'raw', 'beir', args.dataset, 'corpus.jsonl')
    dataset = args.dataset.replace("/", "_").replace("\\", "_")
    if args.mode == "title":
        output_path = os.path.join("data", "processed", "beir", dataset, "synthetic", "titles.jsonl")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        synthesize_title_for_dataset(input_path, output_path, args.start_index, args.end_index)
    else:
        output_path = os.path.join("data", "processed", "beir", dataset, "synthetic", "queries.jsonl")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        synthesize_queries_for_dataset(input_path, output_path, args.start_index, args.end_index)
