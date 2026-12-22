from pathlib import Path
from typing import List, Dict
import json

datadir = Path("updated_datasets")

if not datadir.exists():
    raise RuntimeError("Error 404: data directory not found!")

def index(dataset: List[Dict[str,str]]):
    index_data = []
    titles = dataset[-1]['TitleID']
    for data in dataset:
        if 'DocumentID' in data.keys() and data['PassageID'] not in titles:
            content = {
                'ChunkID': f"{data['DocumentID']}:{data['PassageID']}",
                'DocumentID': f"{data['DocumentID']}",
                'PassageID': f"{data['PassageID']}",
                'Titles': data['title'],
                'Text': data['Passage'],
                'Embed_text': ' > '.join(data['title'])+"\n\n"+data['Passage']
            }
            index_data.append(content)
    return index_data

def generate_indices():
    datafiles = sorted(datadir.glob("*.json"))
    with open("index_records.jsonl",'w',encoding='utf-8') as f:
        with open("index_logger.txt",'a',encoding='utf-8') as log:
            for file in datafiles:
                with open(file,'r',encoding='utf-8') as data:
                    dataset = json.load(data)
                records = index(dataset)
                try:
                    for record in records:
                        f.write(json.dumps(record, ensure_ascii=False)+"\n")
                        log.write(f"[Success]: {record['ChunkID']} successfully added!\n")
                except Exception as ex:
                    log.write(f"[ERROR]: {record['ChunkID']} failed due to {ex}\n")

if __name__ == "__main__":
    generate_indices()