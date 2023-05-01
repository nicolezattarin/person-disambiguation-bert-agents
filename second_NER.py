import spacy
import pandas as pd
from tqdm import tqdm
nlp = spacy.load("en_core_web_sm")

def get_ner(text):
    doc = nlp(text)
    ent = {doc.ents[i].text: doc.ents[i].label_ for i in range(len(doc.ents))}
    return ent

def get_person_name (entities):
    if "PERSON" in entities.values():
        for k, v in entities.items():
            if v == "PERSON":
                return k
    else:
        return None


if __name__ == "__main__":

    # load data
    df = pd.read_pickle("data/named_data.pkl")
    import tqdm
    tqdm.tqdm.pandas()

    data = df['person_name'].progress_apply(lambda x: get_person_name(get_ner(x)))
    df['actual_name'] = data
    df = df[df['actual_name'].notnull()]
    df.to_pickle("data/actual_names.pkl")
