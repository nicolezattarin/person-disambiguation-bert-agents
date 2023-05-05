import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import re
import glob

def main(N):

    #####################
    # reduce
    #####################

    df = pd.read_pickle("data/masked_names.pkl")
    single_articles = df.drop_duplicates(subset=["clean_name", "body"], keep="first")
    name_counts = single_articles["clean_name"].value_counts()
    name_counts.to_csv("data/name_counts.csv")
            
    # top N names
    top_names = name_counts[:N].index
    reduced_df = single_articles[single_articles["clean_name"].isin(top_names)].reset_index(drop=True)

    # at least 2 occurences
    names = reduced_df["clean_name"]
    names = [n.strip() for n in names]
    bodies = reduced_df["masked_body"]

    # save
    if not os.path.exists("data/reduced"):
        os.makedirs("data/reduced")

    with open("data/reduced/bodies.txt", "w") as f:
        for body in bodies:
            f.write(body + "\n")

    with open("data/reduced/names.txt", "w") as f:
        for name in names:
            f.write(name + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=30, help="number of names to keep")
    args = parser.parse_args()

    main(args.N,)