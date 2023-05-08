# unzip everything in the data folder

import glob
import tarfile
import os
import tqdm
import pandas as pd
import bs4
# silent warnings from bs4
import warnings
import pandas as pd
warnings.filterwarnings("ignore", category=UserWarning, module='bs4')

def main(
        unzip=False,
        merge=False,

) -> None:
    ############################################
    # unzip everything in the data folder
    ############################################

    if unzip:
        file_format1 = "data/zipped/*/*/*.tar"
        file_format2 = "data/zipped/*/*.tgz"
        files = glob.glob(file_format1)
        files.extend(glob.glob(file_format2))
        print (f"Found {len(files)} files")
        for file in files: # unzip in a unzipped folder
            if file.endswith(".tgz"):
                tar = tarfile.open(file, "r:gz")
            else:
                tar = tarfile.open(file, "r:")
            
            year = file.split("/")[-2]
            this_folder = f"data/unzipped/{year}"
            tar.extractall(this_folder)

            tar.close()


    ############################################
    # parse html
    ############################################
    def parse_html(filename):
        with open(filename, "r") as f:
            html = f.read()
        html = bs4.BeautifulSoup(html, "html.parser")

        # title is between <title> and </title>

        title = html.find("title").text.lower()

        # date has <meta content="1" name="publication_day_of_month"/>

        day = html.find("meta", {"name": "publication_day_of_month"})["content"]
        month = html.find("meta", {"name": "publication_month"})["content"]
        year = html.find("meta", {"name": "publication_year"})["content"]
        date = pd.to_datetime(f"{year}-{month}-{day}")

        # online section is <meta content="Business Day" name="online_sections"/>
        online_section = html.find("meta", {"name": "online_sections"})["content"].lower()

        # maybe use taxonomic_classifier and general_descriptor

        # lead paragraph is
        #   <block class="lead_paragraph">
        #     <p>LEAD: The humorists Veronica Geng and Ian Frazier will read from their works on Monday at 8 P.M. at the 92d Street Y, at Lexington Avenue. Both writers are on the staff of The New Yorker magazine and have written for other publications. Tickets are $8. Information: 996-1100.</p>
        #   </block>

        lead_paragraph = html.find("block", {"class": "lead_paragraph"})
        # remove <p> and </p>
        lead_paragraph = lead_paragraph.text.replace("<p>", "").replace("</p>", "").replace("\n", "")

        # body is
        # <block class="full_text">
        #     <p>LEAD: The humorists Veronica Geng and Ian Frazier will read from their works on Monday at 8 P.M. at the 92d Street Y, at Lexington Avenue. Both writers are on the staff of The New Yorker magazine and have written for other publications. Tickets are $8. Information: 996-1100.</p>
        #     <p>The humorists Veronica Geng and Ian Frazier will read from their works on Monday at 8 P.M. at the 92d Street Y, at Lexington Avenue. Both writers are on the staff of The New Yorker magazine and have written for other publications. Tickets are $8. Information: 996-1100.</p>
        # </block>

        body = html.find("block", {"class": "full_text"})
        # remove <p> and </p>, and newlines
        body = body.text.replace("<p>", "").replace("</p>", "").replace("\n", "")


        return {
            "title": title,
            "date": date,
            "online_section": online_section,
            "lead_paragraph": lead_paragraph,
            "body": body,
        }

    # test
    # parse_html("data/nyt_corpus/data/unzipped/2004/02/01/1555154.xml")

    
    all_files = glob.glob("data/unzipped/*/*/*/*.xml")
    delta = 10000
    file_range = (200000, 200000+delta)

    if not os.path.exists("data/parsed"):
        os.makedirs("data/parsed")

    while file_range[1] < len(all_files):
        print (f"Processing files {file_range[0]} to {file_range[1]} out of {len(all_files)}")
        df = pd.DataFrame()
        perc_error = 0
        files = all_files[file_range[0]:file_range[1]]
        for file in tqdm.tqdm(files):
            try:
                df = pd.concat([df, pd.DataFrame([parse_html(file)])])
            except:
                perc_error += 1
        df.to_pickle(f"data/parsed/data_{file_range[0]}_{file_range[1]}.pkl")
        print (f"Error with {perc_error/len(files)*100}% of files")
        file_range = (file_range[1], file_range[1]+delta)


    ############################################
    # merge all files
    ############################################
    
    if merge:
        files = glob.glob("data/parsed/*.pkl")
        df = pd.DataFrame()
        for file in tqdm.tqdm(files):
            df = pd.concat([df, pd.read_pickle(file)])
        df.to_pickle("data/parsed/data.pkl")
    else:
        df = pd.read_pickle("data/parsed/data.pkl").reset_index(drop=True)

    # remove lead:
    df["lead_paragraph"] = df["lead_paragraph"].apply(lambda x: x.replace("lead: ", ""))
    df["body"] = df["body"].apply(lambda x: x.replace("lead:", ""))
    df = pd.read_pickle("data/parsed/data.pkl").reset_index(drop=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--unzip", action="store_true", default=False)
    parser.add_argument("--merge", action="store_true", default=False)
    args = parser.parse_args()

    main(
        unzip=args.unzip,
        merge=args.merge,
    )