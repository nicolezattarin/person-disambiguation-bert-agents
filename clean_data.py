import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import re
import glob


regex_delete = [
            r"semi[a-zA-Z]+",
            r"^the ",
            r"^today ",
            r"service |services ",
            r"senator |senor |senora ",
            r"jr\.?|sr\.?|senior\.?",
            r"^said [a-zA-Z]+",
            r"[ ]{2,}",
            r"\.{2,}",
            r"^added ",
            r"^agencies ^agency | agencies$| agency$|^agent |^agents ",
            r"^that ",
            r"^theater ",
            r"^them  |^this |^those |^they |^there |^these ",    
            r"^there "
            r"^think ",
            r"^thing |^things ",
            r"^times  ",
            r"^traded |^traders |^trading |^tradition |^transactions |^transamerica ",
            r"^traffic |^trafficking |^travel |^trial |^tuesday |^turkish |^twins ",
            r"^training |^transcendent |^transformation |^transformed |^transgressions |^trattoria ",
            r"^uncle |^aunt | uncle$| aunt$",
            r"^undergr[a-z]+ ",
            r"^unit[a-z]+ ",
            r"^union |^university ",
            r"^up[a-z]+ ",
            r"^trans[a-z]+ ",
            r"^academia |^academy |^academics |^academicians |^academically |^agencies |^academic ",
            r"^acc[a-z]+ ",
            r"^acquired |^acquisition[s]? ",
            r'^across',
            r'^ago[a-z]{0,} ',
            r'^agree[a-z]+ ',
            r'^ahead[a-z]+ ',
            r'^act[a-z]+ ',
            r'^admin[a-z]+ |^admitted ',
            r'^aff[a-z]+ ',
            r'^africa ',
            r'^afternoon |^after[a-z]+ ',
            r'^again[a-z]+ ',
            r'^air[a-z]{0,} ',
            r'^alla ',
            r'^alto ',
            r'^america |^american |^americans ',
            r'^announced ',
            r'^another ',
            r'^any[a-z]+ ',
            r'^apart[a-z]+ ',
            r'^appear[a-z]+ ',
            r'^appl[a-z]+ ',
            r'^appendix[a-z]+ ',
            r'^appl[a-z]+ ',
            r'^appo[a-z]+ ',
            r'^appro[a-z]+ ',
            r'^april ',
            r'^assembl[a-z]+ ',
            r'^ass[a-z]+ ',
            r'^associ[a-z]+ ',
            r'^astr[a-z]+ ',
            r'^athl[a-z]+ ',
            r'^att[a-z]+ ',
            r'^back ',
            r'^bank[a-z]{0,} ',
            r'^bay ',
            r'^big ',   
            r'^board[a-z]+ ',
            r' \. ',
            r'^bon ',
            r'^band ',
            r'^before ',
            r'^begin |^beg[a-z]+ |^behav[a-z]+ |^behind |^belgium |^believ[a-z]+ |^bidding |^box ',
            r'^broadcas[a-z]+ ',
            r'^broadway ',
            r'^broke[a-z]+ ',
            r'^brought ',
            r'^brow[a-z]+ ',
            r'^build[a-z]+ ',
            r'^bus[a-z]+ ',
            r'^but ',
            r'^buy[a-z]+ ',
            r'^candidate[a-z]+ ',
            r'^card[a-z]+ ',
            r'^career[s]? |^carefree ',
            r'^chicago ',
            r'^children ',
            r'^choreograph[a-z]+ ',
            r'^chosen ',
            r'^cinema ',
            r'^city ',
            r'^cinnamon ',
            r'^circuit ',
            r'^city |^citizen ',
            r'^class[a-z]+ ',
            r'^close[a-z]+ ',
            r'^coach |^coach[a-z]{0,} ',
            r'^coast[a-z]+ ',
            r'^coffee ',
            r'^colleague ',
            r'^college ',
            r'^color ',
            r'^colony ',
            r'^columbia |^comb[a-z]+ ',
            r'^comment ',
            r'^commission[a-z]+ ',
            r'^commit[a-z]+ ',
            r'^common[a-z]+ ',
            r'^commun[a-z]+ ',
            r'^comp[a-z]+ ',
            r'^complet[a-z]+ ',
            r'^con[cfdgn][a-z]+ ',
            r'^congress[a-z]+ ',
            r'^condi[a-z]+ ',
            r'^contra[a-z]+ ',
            r'^control[a-z]+ ',
            r'^corpor[a-z]+ ',
            r'^conv[a-z]+ ',
            r'^cooper[a-z]+ ',
            r'^corazon ',
            r'^corp[a-z]+ ',
            r'^correct[a-z]{0,} ',
            r'^costs ',
            r'^coun[a-z]+ ',
            r'^count[a-z]+ ',
            r'^countr[a-z]+ ',
            r'^court |^courts ',
            r'^cover[a-z]+ ',

            r'^yesterday |^year ',
            r'^years ',
            r'^wright |^write[a-z]+ |^wrong |^worry |^world |^work[a-z]{0,} |^words |^wom[ae]n ',
            r'^witnesses |^when ',
            r'^with[a-z]{0,} ',
            r'^withe[a-z]{0,} ',
            r'^week[a-z]{0,} ',
            r'^wednesday ',
            r'^weapons ',

            r'^vote[a-z]{0,} ',
            r'^violence ',
            r'^victims ',
            r'^veterans ',
            r'^vanished ',

            r'^usual ',
            r'^united ',
            r'^us[e] ',
            r'^un[a-z]+ ',

            r'^tournament ',
            r'^tennessee ',
            r'^team ',
            r'^system[a-z]{0,} ',
            r'^symphony ',
            r'^sweet ',
            r'^surgery ',
            r'^surviv[a-z]+ ',
            r'^surpris[a-z]+ ',
            r'^suppo[a-z]+ ',
            r'^super[a-z]+ ',
            r'^sunshine ',
            r'^sunday ',
            r'^sub[a-z]+ ',
            r'^sty[a-z]+ ',
            r'^stud[a-z]+ ',
            r'^struc[a-z]+ ',
            r'^stri[a-z]+ ',
            r'^stron[a-z]+ ',
            r'^stre[a-z]+ ',
            r'^strawberry ',
            r'^stop ',
            r'^stock[a-z]+ ',
            r'^store[a-z]{0,} ',
            r'^state[s]? ',
            r'^state[a-z]{0,} ',
            r'^squirrel[a-z]+ ',
            r'^spot |^sport |^spitz |^spirits ',
            r'^speedy ',
            r'^speak[a-z]+ ',
            r'^space ',
            r'^south[a-z]{0,} ',
            r'^soon ',
            r'^society ',
            r'^smooth ',
            r'^sister |^since ',
            r'^sentenc[a-z]+ ',
            r'^secur[a-z]+ ',
            r'^secon[a-z]+ ',
            r'^secret[a-z]+ ',
            r'^season[a-z]{0,} ',
            r'^school |^school[a-z]+ ',
            r'^schedule ',
            r'^saturday ',
            r'^say |^saw |^save[a-z]+ |^saying |^says ',

            r'^ridge ',
            r'^restaur[a-z]+ ',
            r'^respons[a-z]+ ',
            r'^respectiv[a-z]+ ',
            r'^resolved[a-z]+ ',
            r'^result[a-z]+ ',
            r'^resign[a-z]+ ',
            r'^resid[a-z]+ ',
            r'^reser[a-z]+ ',
            r'^requ[a-z]+ ',
            r'^repre[a-z]+ ',
            r'^repor[a-z]+ ',
            r'^repl[a-z]+ ',
            r'^remo[a-z]+ ',
            r'^remai[a-z]+ ',
            r'^releas[a-z]+ ',
            r'^relat[a-z]+ ',
            r'^regul[a-z]+ ',
            r'^recuce ',
            r'^record[a-z]{0,} ',
            r'^recei[a-z]+ ',
            r'^reason[a-z]+ ',
            r'^real[a-z]+ ',

            r'^quest[a-z]+ ',
            r'^quick[a-z]+ ',
            r'^quart[a-z]+ ',

            r'^purpose ',
            r'^public[a-z]+ ',  
            r'^prosec[a-z]+ ',
            r'^propos[a-z]+ ',
            r'^protest[a-z]+ ',
            r'^prope[a-z]+ ',
            r'^promot[a-z]+ ',
            r'^proj[a-z]+ ',
            r'^progr[a-z]+ ',
            r'^prof[a-z]+ ',
            r'^produc[a-z]+ ',
            r'^proble[a-z]+ ',
            r'^proce[a-z]+ ',
            r'^priv[a-z]+ ',
            r'^priso[a-z]+ ',
            r'^primary ',
            r'^press[a-z]+ ',
            r'^presid[a-z]+ ',
            r'^powe[a-z]+ ',
            r'^possibl[a-z]+ ',
            r'^positi[a-z]+ ',
            r'^population ',
            r'^politi[a-z]+ ',
            r'^police[a-z]+ ',
            r'^polic[a-z]+ ',
            r'^point[a-z]+ ',
            r'^poindexter |^plum ',
            r'^play[a-z]+ ',
            r'^plan[a-z]+ ',
            r'^place[a-z]+ ',
            r'^pittsburgh ',
            r'^pitch[a-z]+ ',
            r'^percent '
            r'^people '
            r'^partne[a-z]+ ',
            r'^particip[a-z]+ ',
            r'^parents ',

            r'^oxford ',
            r'^over[a-z]+ ',
            r'^out[a-z]+ ',
            r'^other[a-z]+ ',
            r'^orthodox[a-z]+ ',
            r'^order[a-z]+ ',
            r'^organiz[a-z]+ ',
            r'^optim[a-z]+ ',
            r'^oppos[a-z]+ ',
            r'^operat[a-z]+ ',
            r'^open ',
            r'^on ',
            r'^one ',
            r'^old ',
            r'^offic[a-z]+ ',
            r'^off ',
            r'^october ',
            r'^obser[a-z]+ ',

            r'^nuevo ',
            r'^now ',
            r'^november ',
            r'^notre dame ',
            r'^nothing ',
            r'^not ',
            r'^north ',
            r'^non[a-z]+ ',
            r'^none ',
            r'^no ',
            r'^news[a-z]+ ',
            r'^new ',
            r'^named ',
            r'^name[a-z]+ ',
            
            r'^museum[a-z]+ ',
            r'^museum ',
            r'^music[a-z]+ ',
            r'^mule[a-z]+ ',
            r'^much ',
            r'^mr |^ms |^mrs |^miss |^mr. |^ms. |^mrs. |^miss. ',
            r'^move[a-z]+ ',
            r'^movie[a-z]+ ',
            r'^mount[a-z]+ ',
            r'^month[a-z]+ ',
            r'^monday ',
            r'^mother ',
            r'^more ',
            r'^most ',
            r'^mosaic ',
            r'^moments ',
            r'^model[a-z]+ ',
            r'^missiles[a-z]+ ',
            r'^minute[a-z]+ ',
            r'^minist[a-z]+ ',
            r'^minimum[a-z]+ ',
            r'^memori[a-z]+ ',
            r'^member[a-z]+ ',
            r'^meet[a-z]+ ',
            r'^media[a-z]+ ',
            r'^medicin[a-z]+ ',
            r'^md ',
            r'^me ',
            r'^mayor[a-z]+ ',
            r'^material ',
            r'^magazine[a-z]+ ',
            r'^machine[a-z]+ ',

            r'^lunch[a-z]+ ',
            r'^limit[a-z]+ ',
            r'^like[a-z]{0,} ',
            r'^light[a-z]{0,} ',
            r'^letter[a-z]{0,} ',
            r'^life[a-z]{0,} ',
            r'^legislat[a-z]{0,} ',
            r'^left ',
            r'^leader[a-z]{0,} ',
            r'^lead[a-z]{1,} ',
            r'^later[a-z]{0,} ',
            r'^language[a-z]{0,} ',

        ]
 # mask 
def is_valid(name):
    # at leat 2 words
    non_dotted = name.replace(".", "")
    lengths = np.array([len(w) for w in non_dotted.split()])
    nchars = len(non_dotted)
    # one and only one upper case per word
    for word in non_dotted.split():
        if word.isupper():
            return False # all upper case
        elif word[0].isupper() and word[1:].islower():
            continue
        else:
            return False

    if len(name.split()) < 2:
        return False
    # if only spaced letters or letters with a dot
    elif np.all(lengths <= 2):
        return False
    elif nchars > 30:
        return False  
    else:
        return True

def all_names (df):
    all_names = df["clean_name"].unique()
    # save in txt
    with open("data/all_names.txt", "w") as f:
        for name in all_names:
            f.write(name + "\n")
    return df 

def clean_name(name):
    # special chars:
    special_chars  = ['"', "''", "'s", '$', ',', '&', ':', ')', '^', 'nan', '=', '*',
                        '%', '/', '[', ']', '(', '?', ';', '!', '+', '#', ]


    for char in special_chars:
        name = name.replace(char, " ")

    regex_space = [
        r"\d+",
    ]
    for r in regex_space:
        name = re.sub(r, " ", name)
    # dot between two letters should be a space
    name = re.sub(r"([a-zA-Z])\.([a-zA-Z])", r"\1 \2", name)
    name = name.strip(".").strip()
    
    # remove titles and honorifics
    to_remove = [r"jr\.?|sr\.?|senior\.?|Jr\.?|Sr\.?|Senior\.?",
                 r"mr\.?|ms\.?|mrs\.?|miss\.?|Mr\.?|Ms\.?|Mrs\.?|Miss\.?",
                    r"dr\.?|Dr\.?", 
                    r"prof\.?|Prof\.?",
                    r"pres\.?|Pres\.?",
                    r"gov\.?|Gov\.?",
    ]
    for r in to_remove:
        name = re.sub(r, "", name)

    # dots at the beginning
    name = name.strip(".").strip()

    return name

from itertools import chain, combinations
def powerset(iterable):
    s = list(iterable)
    l = list(chain.from_iterable(combinations(s, r) for r in range(len(s)+1)))
    # remove empty tuple
    l.pop(0)
    # merge content of tuples
    l = [' '.join(tup) for tup in l]
    return l

def main(merge):
    ############################
    #   merge
    ############################
    if merge:
        names = glob.glob("data/named/named_*.pkl")
        names.sort()
        df = pd.DataFrame()
        for i, name in enumerate(names):
            df = pd.concat([df, pd.read_pickle(name)])
            print (f"Processing file {i}, {name}")
        
        df = df.reset_index(drop=True)
        df.to_pickle("data/named_merged.pkl")
    else:
        df = pd.read_pickle("data/named_merged.pkl")

    ############################
    # clean names
    ############################
    tqdm.pandas()
    # clean names
    print ("Cleaning names")
    df["clean_name"] = df["person_name"].progress_apply(lambda x: clean_name(x))

    # valid names
    print ("Finding valid names")
    mask = df["clean_name"].progress_apply(lambda x: is_valid(x))
    df = df[mask].reset_index(drop=True)
    df = all_names(df)


    ############################
    # mask names
    ############################
    # mask the name and any subset of the name
    print ("Masking names")
    df["masked_body"] = df.apply(lambda x: x["body"].replace(x["person_name"], "[NAME]"), axis=1)
    # mask any subset of the name if still present, length from 1 to len(name)-1
    print ("Finding subsets")
    subsets = df["person_name"].progress_apply(lambda x: powerset(x.split()))
    print ("Masking subsets")
    for i, subset in tqdm(enumerate(subsets)):
        for sub in subset:
            df.loc[i, "masked_body"] = df.loc[i, "masked_body"].replace(sub, "[NAME]")
    print ("Saving")
    # remove duplicates
    df.drop_duplicates(subset=["clean_name", "masked_body"], inplace=True)
    df.to_pickle("data/masked_names.pkl")



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge", type=bool, default=False, help="merge all the named files")
    args = parser.parse_args()

    main(args.merge)