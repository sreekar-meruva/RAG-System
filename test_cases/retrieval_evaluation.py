import json
from src.retrieval import Retrieve

with open(r"test_cases\ObliQA_test.json",'r',encoding='UTF-8') as file:
    testset = json.load(file)

def hit_metric(retrieval_ids, actual_ids):
    return 1 if any(id in actual_ids for id in retrieval_ids) else 0

def recall_metric(retrieval_ids, actual_ids):
    if not actual_ids:
        return 0.0
    return (sum([1.0 for id in retrieval_ids if id in actual_ids])/len(actual_ids))

def reciprocal_rank_metric(retrieval_ids, actual_ids):
    for ind,id in enumerate(retrieval_ids):
        if id in actual_ids:
            return 1/(ind+1)
    return 0.0

def retrieval_evaluation(testset: json):
    retriever = Retrieve()
    queries = [{"QuestionID": test["QuestionID"],"Question": test["Question"]} for test in testset]
    retrieval_info = retriever.get_context(queries)

    complete_retrieval_data = []
    for test in testset:
        info = {
            "QuestionID": test["QuestionID"],
            "Question": test["Question"],
            "rrf@k": retrieval_info[test["QuestionID"]]["rrf@k"],
            "final@k": retrieval_info[test["QuestionID"]]["final@k"],
            "passageIDs": [f"{passage['DocumentID']}:{passage['PassageID'].strip('.')}" for passage in test['Passages']],
        }
        complete_retrieval_data.append(info)

    evaluation_info = []
    for qinfo in complete_retrieval_data:
        qeval = {"QuestionID": qinfo['QuestionID']}
        qeval["hit@rrf"] = hit_metric(qinfo["rrf@k"],qinfo["passageIDs"])
        qeval["hit@final"] = hit_metric(qinfo["final@k"],qinfo["passageIDs"])
        qeval["recall@rrf"] = recall_metric(qinfo["rrf@k"],qinfo["passageIDs"])
        qeval["recall@final"] = recall_metric(qinfo["final@k"],qinfo["passageIDs"])
        qeval["reciprocal_rank@rrf"] = reciprocal_rank_metric(qinfo["rrf@k"],qinfo["passageIDs"])
        qeval["reciprocal_rank@final"] = reciprocal_rank_metric(qinfo["final@k"],qinfo["passageIDs"])
        evaluation_info.append(qeval)

    return evaluation_info

evaluation_set = retrieval_evaluation(testset)

with open("retrieval_evaluation_metrics.json",'w',encoding="utf-8") as file:
    json.dump(evaluation_set, file, indent=2)

    