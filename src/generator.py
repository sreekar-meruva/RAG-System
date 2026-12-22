import os
import numpy as np
from dotenv import load_dotenv
import json
from typing import List, Dict
from sentence_transformers import SentenceTransformer

load_dotenv()

transformer = os.getenv("EMBEDDING_MODEL")

model = SentenceTransformer(transformer)

def generate_embeddings(index_records: List[Dict[str,str]]):
    records = [record for record in index_records if record['Embed_text'].strip()]
    chunk_ids = [record['ChunkID'] for record in records]
    embeddings = model.encode([record['Embed_text'] for record in records],normalize_embeddings=True)
    return embeddings, chunk_ids

def record_embedding_generator():
    with open(r"index_records.jsonl",'r',encoding='utf-8') as file:
        index_records = [json.loads(line) for line in file if line.strip()]
    embeddings,chunk_ids = generate_embeddings(index_records)
    np.savez("embeddings.npz",embeddings=embeddings,ids=chunk_ids, model=transformer)

if __name__=="__main__":
    record_embedding_generator()