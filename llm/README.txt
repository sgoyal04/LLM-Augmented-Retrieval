How to use LLM script



Pre-requisites

- go to ollama.com and install the app; make sure it's running in the background
- run "ollama run llama3.1" in terminal; this will download llama3.1 8b model; type "/bye" to quit afterwards
- make sure to pip install ollama



Script Command

python llm/llm_synthesize.py dataset mode --start_index --end_index

Should be run at project directory

command-line args
dataset: name of the dataset to process, like 'arguana'
mode: 'title' or 'queries'
start_index (optional): which line in raw corpus.jsonl we should start processing, default to None (start from line 0)
end_index (optional): which line in raw corpus.jsonl we should stop processing (not inclusive), default to None (end at end of file)

Note:
start_index and end_index are here to help process large datasets in multiple runs.
If you want to re-process a dataset from the start, make sure to delete corresponding files that already exist in llm_synthesized_data,
because the script only does append, not overwrite.