"""
War and Peace RAG with Spoiler Protection
==========================================
Query the book without spoilers beyond your current reading position.

Usage:
    1. Download War and Peace from Project Gutenberg (plain text UTF-8)
    2. Run: python war_and_peace_rag.py ingest path/to/war_and_peace.txt
    3. Run: python war_and_peace_rag.py query "Who is Prince Andrei?" --volume 1 --part 2 --chapter 5
"""

import argparse
import re
import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import anthropic
import chromadb
from chromadb.utils import embedding_functions


# ============================================================================
# PARSING - Extract chapters from Project Gutenberg text
# ============================================================================

def parse_war_and_peace(filepath: str) -> list[dict]:
    """
    Parse War and Peace into chunks with book/chapter metadata.
    Returns list of {book, chapter, text, chunk_id}
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Project Gutenberg has headers/footers - try to strip them
    # Look for the actual start of the book (non-indented BOOK markers, not ToC)
    start_markers = ["\nBOOK ONE", "\r\nBOOK ONE", "\nCHAPTER I", "\nBOOK 1"]
    end_markers = ["*** END OF THE PROJECT GUTENBERG", "End of Project Gutenberg"]

    start_idx = 0
    for marker in start_markers:
        idx = text.find(marker)
        if idx != -1:
            start_idx = idx + 1  # Skip the leading newline
            break
    
    end_idx = len(text)
    for marker in end_markers:
        idx = text.find(marker)
        if idx != -1:
            end_idx = idx
            break
    
    text = text[start_idx:end_idx]
    
    # War and Peace structure: BOOK ONE/TWO/etc, then CHAPTER I/II/etc
    # Also has FIRST EPILOGUE, SECOND EPILOGUE
    
    chunks = []
    
    # Pattern to match book headers (must be at start of line, ALL CAPS)
    # Order matters: longer names first (FOURTEEN before FOUR, THIRTEEN before THREE, etc.)
    book_pattern = re.compile(
        r'^(BOOK\s+(FIFTEEN|FOURTEEN|THIRTEEN|TWELVE|ELEVEN|TEN|NINE|EIGHT|SEVEN|SIX|FIVE|FOUR|THREE|TWO|ONE)|'
        r'FIRST\s+EPILOGUE|SECOND\s+EPILOGUE)',
        re.MULTILINE
    )

    # Pattern to match chapter headers (must be at start of line, ALL CAPS)
    chapter_pattern = re.compile(
        r'^CHAPTER\s+([IVXLC]+|\d+)',
        re.MULTILINE
    )
    
    # Convert book names to numbers
    book_name_to_num = {
        'ONE': 1, 'TWO': 2, 'THREE': 3, 'FOUR': 4, 'FIVE': 5,
        'SIX': 6, 'SEVEN': 7, 'EIGHT': 8, 'NINE': 9, 'TEN': 10,
        'ELEVEN': 11, 'TWELVE': 12, 'THIRTEEN': 13, 'FOURTEEN': 14, 'FIFTEEN': 15,
        'FIRST EPILOGUE': 16, 'SECOND EPILOGUE': 17
    }
    
    def roman_to_int(s: str) -> int:
        """Convert Roman numeral to integer."""
        if s.isdigit():
            return int(s)
        roman = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100}
        result = 0
        prev = 0
        for char in reversed(s.upper()):
            curr = roman.get(char, 0)
            if curr < prev:
                result -= curr
            else:
                result += curr
            prev = curr
        return result
    
    # Split into books first
    book_splits = list(book_pattern.finditer(text))
    
    current_book = 0
    
    for i, book_match in enumerate(book_splits):
        book_start = book_match.start()
        book_end = book_splits[i + 1].start() if i + 1 < len(book_splits) else len(text)
        book_text = text[book_start:book_end]
        
        # Determine book number
        book_header = book_match.group(0).upper()
        if 'EPILOGUE' in book_header:
            current_book = book_name_to_num.get(book_header.replace('  ', ' ').strip(), current_book + 1)
        else:
            book_num_match = book_match.group(2)
            if book_num_match:
                current_book = book_name_to_num.get(book_num_match.upper(), current_book + 1)
        
        # Now split this book into chapters
        chapter_splits = list(chapter_pattern.finditer(book_text))
        
        if not chapter_splits:
            # No chapters found, treat whole book as one chunk
            chunks.append({
                'book': current_book,
                'chapter': 1,
                'text': book_text.strip()[:8000],  # Limit chunk size
                'chunk_id': f"b{current_book}_c1_p0"
            })
            continue
        
        for j, chap_match in enumerate(chapter_splits):
            chap_start = chap_match.start()
            chap_end = chapter_splits[j + 1].start() if j + 1 < len(chapter_splits) else len(book_text)
            chapter_text = book_text[chap_start:chap_end].strip()
            
            chapter_num = roman_to_int(chap_match.group(1))
            
            # Split long chapters into ~1500 word chunks for better retrieval
            words = chapter_text.split()
            chunk_size = 1500
            
            for k in range(0, len(words), chunk_size):
                chunk_words = words[k:k + chunk_size]
                chunk_text = ' '.join(chunk_words)
                
                chunks.append({
                    'book': current_book,
                    'chapter': chapter_num,
                    'text': chunk_text,
                    'chunk_id': f"b{current_book}_c{chapter_num}_p{k // chunk_size}"
                })
    
    return chunks


# ============================================================================
# VECTOR STORE - Chroma for embeddings + metadata filtering
# ============================================================================

def get_chroma_collection():
    """Get or create the Chroma collection with sentence-transformer embeddings."""
    # Use persistent storage
    db_path = Path(__file__).parent / "chroma_db"
    client = chromadb.PersistentClient(path=str(db_path))
    
    # Use a good free embedding model
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    
    collection = client.get_or_create_collection(
        name="war_and_peace",
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )
    
    return collection


def ingest_book(filepath: str):
    """Parse and ingest the book into Chroma."""
    print(f"Parsing {filepath}...")
    chunks = parse_war_and_peace(filepath)
    print(f"Found {len(chunks)} chunks across {max(c['book'] for c in chunks)} books")
    
    collection = get_chroma_collection()
    
    # Clear existing data
    existing = collection.get()
    if existing['ids']:
        collection.delete(ids=existing['ids'])
    
    # Batch insert
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        collection.add(
            ids=[c['chunk_id'] for c in batch],
            documents=[c['text'] for c in batch],
            metadatas=[{'book': c['book'], 'chapter': c['chapter']} for c in batch]
        )
        print(f"  Ingested {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")
    
    print("Done! Book ingested into vector store.")


def search_with_position_filter(query: str, max_book: int, max_chapter: int, n_results: int = 5) -> list[dict]:
    """
    Search for relevant chunks, filtering to only content up to the reader's position.
    """
    collection = get_chroma_collection()
    
    # Chroma's where filter syntax
    # We want: (book < max_book) OR (book == max_book AND chapter <= max_chapter)
    # Chroma doesn't support OR directly, so we'll filter post-hoc
    
    # Get more results than needed, then filter
    results = collection.query(
        query_texts=[query],
        n_results=n_results * 3,  # Get extra to account for filtering
        include=['documents', 'metadatas', 'distances']
    )
    
    filtered = []
    for doc, meta, dist in zip(
        results['documents'][0],
        results['metadatas'][0],
        results['distances'][0]
    ):
        book = meta['book']
        chapter = meta['chapter']
        
        # Check if this chunk is within reading position
        if book < max_book or (book == max_book and chapter <= max_chapter):
            filtered.append({
                'text': doc,
                'book': book,
                'chapter': chapter,
                'distance': dist
            })
        
        if len(filtered) >= n_results:
            break
    
    return filtered


# ============================================================================
# QUERY - Use Claude to answer based on retrieved context
# ============================================================================

def query_book(question: str, max_book: int, max_chapter: int):
    """
    Answer a question about War and Peace using only content up to the specified position.
    """
    # Retrieve relevant chunks
    chunks = search_with_position_filter(question, max_book, max_chapter, n_results=8)
    
    if not chunks:
        print("No relevant passages found up to your current reading position.")
        return
    
    # Build context
    context_parts = []
    for c in chunks:
        context_parts.append(f"[Book {c['book']}, Chapter {c['chapter']}]\n{c['text']}")
    
    context = "\n\n---\n\n".join(context_parts)
    
    # Query Claude
    client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var
    
    system_prompt = f"""You are a helpful assistant answering questions about War and Peace by Leo Tolstoy.

IMPORTANT: The reader has only read up to Book {max_book}, Chapter {max_chapter}. 
You must ONLY use information from the provided context passages, which come from content they've already read.
Do NOT reveal any plot points, character fates, or events that happen after their current reading position.
If the question cannot be answered from the provided context, say so.

Base your answer solely on the following passages from the book:"""

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        system=system_prompt,
        messages=[
            {
                "role": "user", 
                "content": f"Context passages:\n\n{context}\n\n---\n\nQuestion: {question}"
            }
        ]
    )
    
    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print(f"Reading position: Book {max_book}, Chapter {max_chapter}")
    print(f"{'='*60}\n")
    print(message.content[0].text)
    print()
    
    # Show sources
    print("Sources used:")
    for c in chunks[:3]:
        print(f"  - Book {c['book']}, Chapter {c['chapter']}")


# ============================================================================
# CLI
# ============================================================================

def volume_part_to_book(volume: int, part: int) -> int:
    """
    Convert volume/part notation (e.g. Briggs translation) to internal book number.

    Volume I:   Parts 1-3  -> Books 1-3
    Volume II:  Parts 1-5  -> Books 4-8
    Volume III: Parts 1-3  -> Books 9-11
    Volume IV:  Parts 1-4  -> Books 12-15
    Epilogue (volume 0): Parts 1-2 -> Books 16-17
    """
    mapping = {
        (1, 1): 1, (1, 2): 2, (1, 3): 3,
        (2, 1): 4, (2, 2): 5, (2, 3): 6, (2, 4): 7, (2, 5): 8,
        (3, 1): 9, (3, 2): 10, (3, 3): 11,
        (4, 1): 12, (4, 2): 13, (4, 3): 14, (4, 4): 15,
        (0, 1): 16, (0, 2): 17,
    }
    book = mapping.get((volume, part))
    if book is None:
        valid = ", ".join(f"vol {v} part {p}" for v, p in sorted(mapping.keys()))
        raise ValueError(f"Invalid volume {volume}, part {part}. Valid combinations: {valid}")
    return book


def main():
    parser = argparse.ArgumentParser(description="War and Peace RAG with spoiler protection")
    subparsers = parser.add_subparsers(dest='command', required=True)

    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest the book into the vector store')
    ingest_parser.add_argument('filepath', help='Path to War and Peace plain text file')

    # Query command
    query_parser = subparsers.add_parser('query', help='Ask a question about the book')
    query_parser.add_argument('question', help='Your question')
    query_parser.add_argument('--book', type=int, help='Current book number (1-17, 16-17 are epilogues)')
    query_parser.add_argument('--volume', type=int, help='Current volume (1-4, or 0 for epilogue)')
    query_parser.add_argument('--part', type=int, help='Current part within the volume')
    query_parser.add_argument('--chapter', type=int, required=True, help='Current chapter number')

    args = parser.parse_args()

    if args.command == 'ingest':
        ingest_book(args.filepath)
    elif args.command == 'query':
        if args.volume is not None and args.part is not None:
            book = volume_part_to_book(args.volume, args.part)
        elif args.book is not None:
            book = args.book
        else:
            parser.error("Provide either --book or both --volume and --part")
        query_book(args.question, book, args.chapter)


if __name__ == '__main__':
    main()
