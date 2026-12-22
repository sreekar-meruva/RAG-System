from pathlib import Path
from datetime import datetime
import json
import re
from typing import List,Dict

outdir = Path("updated_datasets")
outdir.mkdir(exist_ok=True)

def add_ancestors(dataset: List[Dict[str,str]], datadict: Dict[str,str]):
    titles = []
    for data in dataset:
        id_numbers = data['PassageID'].split(".")
        data['title'] = []
        for indx in range(len(id_numbers)):
            passage_id = '.'.join(id_numbers[:indx])
            if datadict.get(passage_id):
                title = datadict[passage_id].split("\n",1)[0].strip()
                data['title'].append(title)
                titles.append(passage_id)
    dataset.append({
        'TitleID': titles
    })
    return(dataset)

def clean_text(dataset: List[Dict[str,str]]):
    for data in dataset:
        data['Passage'] = re.sub(r"\u200e",'',data['Passage']).strip()
        data['Passage']=re.sub(r"[ \t]+"," ",data['Passage']).strip()

def adapt_data(path: str):
    try:
        file_name = Path(path).name
        with open(path,'r',encoding='utf-8') as f:
            dataset=json.load(f)
        clean_text(dataset)  
        datadict = {data['PassageID'].strip('.'): data['Passage'] for data in dataset}
        updated_dataset = add_ancestors(dataset, datadict)
    except Exception as ex:
            return(f"[ERROR] Unable to adapt {file_name} due to {ex}")
    outpath = outdir/file_name
    tmppath = outdir/(file_name+".tmp")
    with open(tmppath,'w',encoding='utf-8') as f:
        json.dump(updated_dataset,f,ensure_ascii=False, indent=4)
    tmppath.replace(outpath)
    return(f"[SUCCESS] {file_name} dataset is adapted!")

def regulator():
    root_original = Path("original_datasets")
    root_updated = outdir
    original_files = sorted(root_original.glob("*.json"))
    updated_files = [file.name for file in root_updated.iterdir() if file.is_file()]
    for file in original_files:
        if file.name not in updated_files:
            file_log = adapt_data(file)
            with open("file_logger.txt",'a', encoding='utf-8') as f:
                f.write(f"{datetime.now().isoformat(timespec='seconds')}: {file_log}\n")
    return

if __name__=="__main__":
    regulator()