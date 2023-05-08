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
    if not os.path.exists("data/reduced"):
        os.makedirs("data/reduced")

    with open("data/reduced/bodies.txt", "w") as f:
        for body in bodies:
            f.write(body + "\n")

    with open("data/reduced/names.txt", "w") as f:
        for name in names:
            f.write(name + "\n")


NAME_LIST = [
    "Sidney Poitier",
    "Jack Ryan",
    "Frank Robinson",
    "Sol Wachtler",
    "Jamal Crawford",
    "Robert Bork",
    "David Trimble",
    "Richard Gephardt",
    "Lillian Hellman",
    "Patricia Schroeder",
    "David Frost",
    "Robert Duvall",
    "Gary Kasparov",
    "Chen Shui-bian",
    "Herbie Hancock",
    "Peter Brook",
    "Winslow Homer",
    "Mullah Muhammad Omar",
    "John Guare",
    "John Rocker",
    "Roberta Smith",
    "Kurt Cobain",
    "Bob Costas",
    "George Wallace",
    "Sergei Nemchinov",
    "Damien Hirst",
    "Julio Franco",
    "Nick Nolte",
    "William Randolph Hearst",
    "Merkin Concert Hall",
    "Julie Taymor",
    "Cameron Diaz",
    "Mariano Duncan",
    "Bill Cowher",
    "Jack Straw",
    "Jim Leach",
    "Melido Perez",
    "Tom Lehman",
    "Linda Ronstadt",
    "David Axelrod",
    "Catherine Deneuve",
    "Jerrold Nadler",
    "Keith Hamilton",
    "Richard Butler",
    ]

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=30, help="number of names to keep")
    parser.add_argument("--articles_per_person", type=int, default=20, help="number of articles per person")
    args = parser.parse_args()

    main(args.N, args.articles_per_person)