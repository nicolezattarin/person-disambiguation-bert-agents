"""
create a dataset with names that are not in the training set, to see if the model can generalize
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import re
import glob

def main(N, articles_per_person):

    #####################
    # reduce
    #####################
    print ("Reducing data...")
    df = pd.read_pickle("data/masked_names.pkl")
    single_articles = df.drop_duplicates(subset=["clean_name", "body"], keep="first")
    name_counts = single_articles["clean_name"].value_counts()
    name_counts.to_csv("data/name_counts.csv")

    # # top N names
    # top_names = name_counts[:N].index
    # reduced_df = single_articles[single_articles["clean_name"].isin(top_names)].reset_index(drop=True)
    print ("Reducing to names in NAME_LIST...")
    reduced_df = single_articles[single_articles["clean_name"].isin(NAME_LIST)].reset_index(drop=True)

    # random sample of articles per person
    print ("Sampling articles per person...")
    reduced_df = reduced_df.groupby("clean_name").apply(lambda x: x.sample(articles_per_person)).reset_index(drop=True)

    print ("Saving reduced data...")
    names = reduced_df["clean_name"]
    names = [n.strip() for n in names]
    bodies = reduced_df["masked_body"]

    # save
    if not os.path.exists("data/extra_test_dataset"):
        os.makedirs("data/extra_test_dataset")

    with open("data/extra_test_dataset/bodies.txt", "w") as f:
        for body in bodies:
            f.write(body + "\n")

    with open("data/extra_test_dataset/names.txt", "w") as f:
        for name in names:
            f.write(name + "\n")

    # run create dataset with lstm
    MODEL = "lstm"
    print ("Running create_dataset.py...")
    os.system(f'python create_dataset.py --model {MODEL} --save_folder "extra_test_dataset" --load_folder "data/extra_test_dataset"')


NAME_LIST = [
    "Rafael Santana",
    "John Campbell",
    "David Bouley",
    "Ken Follett",
    "Henry Hyde",
    "John Marshall",
    "Steve Finley",
    "Piano Quintet",
    "Saeb Erekat",
    "Hu Yaobang",
    "Deborah Tannen",
    "Anne Tyler",
    "Tommy Salo",
    "Lindsay Lohan",
    "Steve Nash",
    "Robert Rubin",
    "Mark Victor Hansen",
    "Anna Kournikova",
    "Michael Rosenberg",
    "James Thurber",
    "Theo Fleury",
    "Stanley Hill",
    "Mike Bordick",
    "Joe Smith",
    "Corey Pavin",
    "Zina Garrison",
    "Nelson Doubleday",
    "George Martin",
    "Joan Collins",
    "Arthur Mitchell",
    "Willem Dafoe",
    "Wen Ho Lee",
    "Barbara Stanwyck",
    "Pat Gillick",
    "Doris Kearns Goodwin",
    "Bin Laden",
    "Turk Wendell",
    "Bon Jovi",
    "Andy Van Slyke",
    "Julie Krone",
    ]

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=30, help="number of names to keep")
    parser.add_argument("--articles_per_person", type=int, default=40, help="number of articles per person")
    args = parser.parse_args()

    main(args.N, args.articles_per_person)