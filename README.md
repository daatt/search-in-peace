# War and Peace RAG with Spoiler Protection

Ask questions about War and Peace without getting spoilers beyond your current reading position.

## How It Works

1. **Parses** the book into ~1500-word chunks, each tagged with book/chapter metadata
2. **Embeds** chunks using sentence-transformers and stores in ChromaDB
3. **Queries** filter results to only include content ≤ your current reading position
4. **Claude** answers based solely on the filtered context

## Setup

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Set your Anthropic API key
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Download the Book

Get the plain text UTF-8 version from Project Gutenberg:
- https://www.gutenberg.org/ebooks/2600

Direct download: https://www.gutenberg.org/cache/epub/2600/pg2600.txt

## Usage

### 1. Ingest the book (one-time setup)

```bash
python war_and_peace_rag.py ingest pg2600.txt
```

This takes a minute or two to parse and embed all chunks.

### 2. Ask questions

Use `--volume` and `--part` to specify your reading position:

```bash
# You're at Volume 1, Part 2, Chapter 5
python war_and_peace_rag.py query "Who is Prince Andrei and what is his situation?" --volume 1 --part 2 --chapter 5

# You're at Volume 2, Part 3, Chapter 1
python war_and_peace_rag.py query "What has happened to Natasha?" --volume 2 --part 3 --chapter 1

# Epilogue (use --volume 0)
python war_and_peace_rag.py query "How does Pierre change throughout the story?" --volume 0 --part 2 --chapter 99
```

You can also use the flat `--book` numbering (1-17) if you prefer:

```bash
python war_and_peace_rag.py query "Who is Prince Andrei?" --book 2 --chapter 5
```

## Book Structure Reference

| Volume | Parts | Internal books |
|--------|-------|---------------|
| Volume I | Parts 1-3 | Books 1-3 |
| Volume II | Parts 1-5 | Books 4-8 |
| Volume III | Parts 1-3 | Books 9-11 |
| Volume IV | Parts 1-4 | Books 12-15 |
| Epilogue (vol 0) | Parts 1-2 | Books 16-17 |

## Customization Ideas

- **Web UI**: Wrap this in a Flask/FastAPI app with a slider for position
- **Better chunking**: Split on paragraph boundaries instead of word count
- **Reading progress tracking**: Store position in a config file
- **Multiple books**: Generalize the parser for other novels

## Notes

- First run downloads the embedding model (~90MB)
- ChromaDB stores data in `./chroma_db/` directory
- The parser handles Project Gutenberg's formatting; other sources may need tweaks
