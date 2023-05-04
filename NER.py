# NER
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
        # return all the names
        return [k for k, v in entities.items() if v == "PERSON"]
    else:
        return None

    
def name_entity_recognition(df):
    """
    handle bodies with multiple names: create a new row for each name
    """
    # check that there is a column for person name
    print ("Checking for person name column")
    if "person_name" not in df.columns:
        print ("------------------------------------")
        print ("Adding person name column")
        #tqdm pandas apply
        tqdm.pandas()
        df["person_name"] = df["body"].progress_apply(lambda x: get_person_name(get_ner(x)))
    
    # remove rows with no person name
    print ("Removing rows with no person name")
    print ("------------------------------------") 
    df = df[df["person_name"].notnull()]

    # create a new row for each name
    print ("Creating a new row for each name")
    print ("------------------------------------")
    df = df.explode("person_name")
    return df


if __name__ == "__main__":

    # load data
    df = pd.read_pickle("data/clean_data.pkl")


    # # test
    # print (df.head())
    # x = get_ner(df.iloc[4]["body"])
    # print (x.values())
    # print (get_person_name(x))

    # # do it in bunches of 10k
    # ranging = range(0, len(df), 10000)
    # for i in tqdm(ranging):
    #     named = name_entity_recognition(df.iloc[i:i+10000])
    #     named.to_pickle(f"data/named/named_{i}.pkl")
