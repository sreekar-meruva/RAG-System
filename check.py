import json
from pathlib import Path
from typing import List,Dict

def add_ancestors(dataset: List[Dict[str,str]], datadict: Dict[str,str]):
    for data in dataset:
        id_numbers = data['PassageID'].split(".")
        data['title'] = []
        for indx in range(len(id_numbers)):
            passage_id = '.'.join(id_numbers[:indx])
            if datadict.get(passage_id):
                title = datadict[passage_id].split("\n",1)[0].strip()
                data['title'].append(title)
    return(dataset)

def adapt_data(path: str):
    with open(path,'r',encoding='utf-8') as f:
        dataset=json.load(f)
    datadict = {data['PassageID']: data['Passage'] for data in dataset}
    updated_dataset = add_ancestors(dataset, datadict)
    file_name = Path(path).name
    with open(rf'updated_datasets\{file_name}','w',encoding='utf-8') as f:
        json.dump(updated_dataset,f,ensure_ascii=False)

if __name__=="__main__":
    adapt_data(r"original_datasets\dataset.json")