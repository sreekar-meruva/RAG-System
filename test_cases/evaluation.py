import json
from src.retrieval import get_relevant_context
from src.model import get_model_response
import re

with open(r"test_cases\eval_set.json", encoding='utf-8') as f:
    eval = json.load(f)

with open(r"content_info.json", encoding='utf-8') as f:
    chunks = json.load(f)

HYPHENS = "\u2010\u2011\u2012\u2013\u2014\u2212"   # ‐ ‑ ‒ – — −
SINGLE_QUOTES = "\u2018\u2019"                   # ' '
DOUBLE_QUOTES = "\u201c\u201d"                   # " "

REFUSAL = "I don't know based on the provided documents."

def norm(text: str) -> str:
    """Normalize text so a substring match isn't broken by formatting differences."""
    text = re.sub(f"[{HYPHENS}]", "-", text)        # all hyphen/dash variants → -
    text = re.sub(f"[{SINGLE_QUOTES}]", "'", text)  # curly apostrophes → '
    text = re.sub(f"[{DOUBLE_QUOTES}]", '"', text)  # curly quotes → "
    text = re.sub(r"\s+", " ", text)                # any run of whitespace → one space
    return text.strip().lower()

def is_refusal(answer: str):
    return norm(answer) == norm(REFUSAL)

def group_found(group, chunks):
    return any(norm(text) in norm(chunk_text) for text in group for chunk_text in chunks)

def hit_k(evidence, chunks):
    return 1.0 if any(group_found(group,chunks) for group in evidence) else 0.0

def recall_k(evidence, chunks):
    return sum(group_found(group,chunks) for group in evidence)/len(evidence) if evidence else 0.0

def mrr_k(evidence, chunks):
    for rank, chunk in enumerate(chunks, start=1):
        if any(norm(text) in norm(chunk) for group in evidence for text in group):
            return 1/rank
    return 0.0

def keyword_match(must_contain, answer):
    return all(group_found(group,[answer]) for group in must_contain)

def score_generation(item, answer, hit_score=None):
    refusal = is_refusal(answer)
    if item['category'] == "unanswerable":
        return{
            'refused': refusal,
            'correct': refusal
        }
    contains_keywords = keyword_match(item['must_contain'],answer)
    correct = (not refusal) and contains_keywords
    return {
        'refused': refusal,
        'correct': correct,
        'keywords_matched': contains_keywords,
        'correct_without_evidence': (correct and hit_score==0.0)
    }

def generate_metrics():
    items = eval['items']
    metrics = {}
    for item in items:
        id = item['id']
        evidence = item['relevant_evidence']
        response = get_model_response(item['question'])
        answer = response['answer']
        if evidence:
            rrf_chunks = [chunks[indx]['text'] for indx in response['rrf@5']]
            final_chunk_indices = [int(response['rrf@5'][indx]) for indx in response['final@3']]
            final_chunks = [chunks[indx]['text'] for indx in final_chunk_indices]
            rrf_metrics = {
                'hit_score': hit_k(evidence, rrf_chunks),
                'recall_score': recall_k(evidence, rrf_chunks),
                'MRR_score': mrr_k(evidence, rrf_chunks)
            }
            final_metrics = {
                'hit_score': hit_k(evidence, final_chunks),
                'recall_score': recall_k(evidence, final_chunks),
                'MRR_score': mrr_k(evidence, final_chunks)
            }
            metrics[id] = {
                'rrf_metrics': rrf_metrics,
                'reranker_metrics': final_metrics
            }
            metrics[id]['final@3'] = final_chunk_indices
        else:
            metrics[id] = {
                    'rrf_metrics': None,
                    'reranker_metrics': None
                }
        
        metrics[id]['generation'] = score_generation(item, answer,final_metrics['hit_score'])
        metrics[id]['answer'] = answer
            
    with open(r"test_cases/metrics.json",'w', encoding='utf-8') as f:
        json.dump(metrics, f)

if __name__ == "__main__":
    generate_metrics()