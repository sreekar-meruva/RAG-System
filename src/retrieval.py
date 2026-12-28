import os
from dotenv import load_dotenv
from typing import List,Dict
import re
import json
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

load_dotenv()

transformer = os.getenv("EMBEDDING_MODEL")
crossEncoder = os.getenv("ENCODER_MODEL")
if not (transformer and crossEncoder):
    raise ValueError("[ERROR] 404: transformer or cross-encoder value is not set in .env file")
embed_model = SentenceTransformer(transformer)
encoder_model = CrossEncoder(crossEncoder)

STOP_WORDS = {
    "a","an","the","is","are","was","were","be","been","of","to","in","on","for",
    "and","or","by","with","as","at","from","that","this","it","its","what","which",
    "who","when","how","why","does","do","did","can","into","than","their","they"
}

class Retrieve:
    def __init__(self):
        with open(r"index_records.jsonl", encoding='utf-8', mode='r') as file:
            self.data_corpus = [json.loads(line) for line in file]
        self.idText = {corpus['ChunkID']: corpus['Embed_text'] for corpus in self.data_corpus}
        self.metaText = {corpus['ChunkID']: {"Titles": corpus['Titles'], "Text": corpus['Text']} for corpus in self.data_corpus}
        with np.load(r"embeddings.npz") as data:
            self.embeddings = data['embeddings']
            self.chunk_ids = data['ids'].tolist()
            assert str(data['model']) == transformer, f"index built with {data['model']}, querying with {transformer}"
        self.chunk_lexical_tokens = [getLexicalTokens(self.idText[id]) for id in self.chunk_ids]
        self.bm25 = BM25Okapi(self.chunk_lexical_tokens)

    def getLexicalRanking(self,query_tokens: List[str]):
        text_scores = self.bm25.get_scores(query_tokens)
        return np.argsort(text_scores)[::-1]

    def get_relevant_context(self,query: str, rrf_k:int=5, final_k:int=3):
        query_embedding = get_embeddings(query)
        sim_scores = self.embeddings@query_embedding

        query_lexical_tokens = getLexicalTokens(query)
        bm25_ranking = self.getLexicalRanking(query_lexical_tokens)

        embed_ranking = np.argsort(sim_scores)[::-1]
        rrf_ranking = get_rrf_ranking([bm25_ranking, embed_ranking])

        top_k_ind = rrf_ranking[:rrf_k]
        top_k_ids = [self.chunk_ids[indx] for indx in top_k_ind]
        top_k_texts = [self.idText[id] for id in top_k_ids]
        
        final_top = reranker(query, top_k_texts, final_k)
        final_top_ids = [top_k_ids[indx] for indx in final_top]
        blocks = [f"[{cid}] {' > '.join(self.metaText[cid]['Titles'])}\n{self.metaText[cid]['Text']}" for cid in final_top_ids]
        context = "\n\n".join(blocks)
        return {
            'context': context,
            'rrf@k': top_k_ids,
            'final@k': final_top_ids
        }

    def get_context(self, queries:List[Dict[str,str]], rrf_k:int=5, final_k:int=3):
        return {query["QuestionID"]: self.get_relevant_context(query["Question"], rrf_k, final_k) for query in queries}


def get_embeddings(text: str):
    try:
        embedding = embed_model.encode(text, normalize_embeddings=True)
    except Exception as ex:
        raise RuntimeError(f"Unable to generate embeddings due to {ex}")
    return embedding

def reranker(query: str, texts:List[str],final_k:int=3):
    try:
        encoder_input = [(query, text) for text in texts]
        sim_scores = encoder_model.predict(encoder_input)
        top_indices = np.argsort(sim_scores)[::-1]
        top_k = top_indices[:final_k]
    except Exception as ex:
        raise RuntimeError(f"Unable to generate encoder similarity scores due to {ex}")
    return top_k

def getLexicalTokens(text: str):
    words = re.findall(r"\d+(?:\.\d+)+|[a-z0-9]+", text.lower())
    tokens = [word for word in words if word not in STOP_WORDS]
    return tokens

def get_rrf_ranking(rankings: List[List[int]]):
    total_chunks = len(rankings[0])
    rrf_scores = [0]*total_chunks
    for ranking in rankings:
        for position, chunk_idx in enumerate(ranking):
            rrf_scores[chunk_idx]+=(1/(60+position+1))
    rrf_ranking = np.argsort(rrf_scores)[::-1]
    return rrf_ranking
