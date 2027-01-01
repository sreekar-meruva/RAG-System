import json
from typing import List,Dict
from src.retrieval import Retrieve
from pathlib import Path

def hit_metric(retrieval_ids: List[str], actual_ids: List[str]):
    return 1 if any(id in actual_ids for id in retrieval_ids) else 0

def recall_metric(retrieval_ids: List[str], actual_ids: List[str]):
    actual_ids = set(actual_ids)
    if not actual_ids:
        return 0.0
    return (sum([1.0 for id in retrieval_ids if id in actual_ids])/len(actual_ids))

def reciprocal_rank_metric(retrieval_ids: List[str], actual_ids: List[str]):
    for ind,id in enumerate(retrieval_ids):
        if id in actual_ids:
            return 1/(ind+1)
    return 0.0

def average_precision_metric(retrieval_ids: List[str], actual_ids: List[str]):
    precision_scores=[]
    for id in actual_ids:
        if id in retrieval_ids:
            indx = retrieval_ids.index(id)
            precision_scores.append(1/(indx+1))
    if len(precision_scores): return sum(precision_scores)/len(precision_scores)
    return 0.0

def check_coverage(testset,retriever):
    keyset = set(retriever.metaText.keys())
    missing = []
    for test in testset:
        for passage in test["Passages"]:
            id = f"{passage['DocumentID']}:{passage['PassageID']}"
            if id not in keyset:
                missing.append(id)
    total = sum(len(test["Passages"]) for test in testset)
    print(f"Coverage: {((total-len(missing))/total)*100}% of actual passages are present in retrieval set")
    print(f"Missing: {len(missing)} Example: {missing[:10]}")
    if len(missing)>0.05*total:
        print(len([id for id in missing if id.startswith("1:")]))
        raise RuntimeError(f"Coverage is too low {len(missing)}, check for any id formatting issues.")

def retrieval_evaluation(testset: List[Dict[str,str]], rrf_k:int=5, final_k:int=3):
    done = set()
    if Path(r"evaluation_scores.jsonl").exists():
        with open(r"evaluation_scores.jsonl",mode = 'r', encoding="utf-8") as file:
            done = {json.loads(line)["QuestionID"] for line in file if line.strip()}
    retriever = Retrieve()
    check_coverage(testset, retriever)
    rrf_reciprocal_rank = []
    final_reciprocal_rank = []
    rrf_precision_scores = []
    final_precision_scores = []
    with open(r"test_cases/evaluation_scores.jsonl",'a',encoding='utf-8') as file:
        for test in testset:
            if test["QuestionID"] in done:
                continue
            actual_ids = [f"{passage['DocumentID']}:{passage['PassageID']}" for passage in test["Passages"]]
            response = retriever.get_relevant_context(test["Question"], rrf_k, final_k)
            evaluation = {
                "QuestionID": test["QuestionID"],
                "Question": test["Question"],
                "rrf@k": response["rrf@k"],
                "final@k": response["final@k"],
                "PassageID": actual_ids,
                "rrf_scores": {"hit_score": hit_metric(response["rrf@k"], actual_ids),
                            "recall_score": recall_metric(response["rrf@k"], actual_ids),
                            "reciprocal_rank": reciprocal_rank_metric(response["rrf@k"], actual_ids),
                            "average_precision": average_precision_metric(response["rrf@k"], actual_ids)},
                "final_scores": {"hit_score": hit_metric(response["final@k"], actual_ids),
                                 "recall_score": recall_metric(response["final@k"], actual_ids),
                                 "reciprocal_rank": reciprocal_rank_metric(response["final@k"], actual_ids),
                                 "average_precision": average_precision_metric(response["final@k"], actual_ids)}
            }
            rrf_reciprocal_rank.append(reciprocal_rank_metric(response['rrf@k'], actual_ids))
            final_reciprocal_rank.append(reciprocal_rank_metric(response['final@k'], actual_ids))
            rrf_precision_scores.append(average_precision_metric(response['rrf@k'], actual_ids))
            final_precision_scores.append(average_precision_metric(response['final@k'],actual_ids))
            file.write(json.dumps(evaluation, ensure_ascii=False)+"\n")
            file.flush()

    if rrf_reciprocal_rank and final_reciprocal_rank:
        summary_scores = {
            "rrf_mean_reciprocal_rank": sum(rrf_reciprocal_rank)/len(rrf_reciprocal_rank),
            "final_mean_reciprocal_rank": sum(final_reciprocal_rank)/len(final_reciprocal_rank),
            "rrf_mean_average_precision": sum(rrf_precision_scores)/len(rrf_precision_scores),
            "final_mean_average_precision": sum(final_precision_scores)/len(final_precision_scores)
        }
        with open(r"test_cases/evaluation_summary.json",'w',encoding="utf-8") as file:
            json.dump(summary_scores, file, indent=2)

if __name__=="__main__":
    with open(r"test_cases\ObliQA_test.json",'r',encoding='UTF-8') as file:
        testset = json.load(file)
    retrieval_evaluation(testset)