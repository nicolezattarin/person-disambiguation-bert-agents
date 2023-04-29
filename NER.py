# NER
import spacy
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
    
def add_person_name (body):
    """
    if a body has multiple person names
    if the body has no person names, return None
    """
    
    entities = get_ner(body)
    names = get_person_name(entities)
    if names is None:
        return None
    elif len(names) == 1:
        return names[0]
    
def multiple_names(df):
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
        df["person_name"] = df["body"].progress_apply(add_person_name)
    
    # remove rows with no person name
    print ("Removing rows with no person name")
    print ("------------------------------------") 
    df = df[df["person_name"].notnull()]

    # create a new row for each name
    print ("Creating a new row for each name")
    print ("------------------------------------")
    df = df.explode("person_name")
    return df
