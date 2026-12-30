![Cover: three identical wooden figures with a gavel, a violin and a paintbrush, each in front of its own folder, one under a magnifying glass](assets/cover.png)

# Person Disambiguation with BERT and Language Model Agents

## Abstract

Many people share a name, and a program that reads about them has to decide who is meant. Given nine short texts about
"John Stanley", it should find that they describe three men: a judge in India, a blind composer and a comic book artist.
We compare two ways to do this: a small model trained for the task, and a language model agent that goes back to check
its own work. On 40 names that no method had seen before, BERT trained on 6,000 labelled pairs reaches a B-cubed F1 of 0.94.
The agent reaches 0.91 with no training, only 20 practice names to tune it, ahead of the same language model with one
prompt (0.87). The trained model wins narrowly, and the agent is the best choice when no labelled examples exist.

![Filing scores of the eight methods on 40 unseen names](results/scores.png)

## Motivation

News archives, search engines and background checks all break when two people are treated as one, or one
person as two. Matching the name is easy. Deciding who is meant takes reading.

## Method

```mermaid
flowchart LR
    A[Texts about one name] --> B[Drafter<br/>proposes the folders]
    B --> C{Doubt finder<br/>anything suspicious?}
    C -- yes --> D[Investigator<br/>reads just those texts]
    D -- verdict and reason --> E[Split or merge folders]
    E --> C
    C -- no --> F[One folder per person]
```

1. **Drafter.** A language model sees all the texts at once and proposes one folder per person.
2. **Doubt finder.** A cheap similarity score looks for a folder whose halves do not match, or for two folders that look alike.
3. **Investigator.** The same model reads only the doubtful texts, gives a reason and answers "same" or "different".
4. The folders are updated, and the loop runs until no doubt is left.

For John Stanley, the draft mixed the judge with the artist and the composer. The agent split them, giving this reason:

> One John Stanley was blind and involved in music and organ playing in England, the other was a
> Chief Justice in British India with no musical connection or disability.

The score for that name rose from 0.62 to 0.94. One text about the artist's family still ended up alone.

## Results

| Method | Score | 95% interval | Precision | Recall | Names filed perfectly |
|---|---|---|---|---|---|
| BERT on pairs (2023 idea) | 0.94 | 0.90 to 0.97 | 0.94 | 0.94 | 25 of 40 |
| Language model, checking agent | 0.91 | 0.87 to 0.94 | 0.95 | 0.87 | 16 of 40 |
| Language model, one prompt | 0.87 | 0.83 to 0.90 | 0.92 | 0.84 | 11 of 40 |
| Text similarity (embeddings) | 0.87 | 0.82 to 0.91 | 0.84 | 0.92 | 13 of 40 |
| Shared words (TF-IDF) | 0.73 | 0.69 to 0.76 | 0.77 | 0.73 | 2 of 40 |
| Every text on its own | 0.56 | 0.54 to 0.58 | 1.00 | 0.39 | 0 of 40 |
| LSTM on pairs (2023 idea) | 0.56 | 0.53 to 0.59 | 0.78 | 0.45 | 0 of 40 |
| Everything in one folder | 0.49 | 0.47 to 0.50 | 0.32 | 1.00 | 0 of 40 |

The score is B-cubed F1, averaged over names. Precision falls when a folder mixes people, and recall falls
when one person is spread over several folders.

What the numbers say:

- **Training pays off if you have examples.** BERT beats the agent by 0.03 on average (95% interval 0.00 to 0.06) and files
  25 names perfectly against 16. It needed 6,000 labelled pairs and about 35 minutes of training on 4 CPU cores.
- **Without examples, the agent is the best choice.** Compared with its own draft, it improved 12 names, made 2 worse and
  left 26 as they were. The average gain is 0.04 (95% interval 0.01 to 0.06).
- **Checking costs more.** The agent used 175 model calls for the 40 names instead of 40, and 2.2 times the time.
- **The language model is too suspicious.** Its "same person" verdicts were right 17 times out of 19, its "different"
  verdicts only 84 times out of 116. The practice names showed the same pattern, which is why a split needs both
  the similarity score and the model to agree.
- **Text similarity is a strong rival.** It takes seconds and matches the single prompt.
- **The LSTM learned nothing useful.** It starts from zero, without BERT's knowledge of English, and scores the same as
  leaving every text on its own. The same code learns an easy version of the task perfectly, so a coding error is unlikely.

A natural next step is to combine the two: let BERT find the doubts and the language model explain them.

## Data

| | Names | People | Texts |
|---|---|---|---|
| Training (LSTM, BERT and TF-IDF only) | 3,000 | 7,176 | 19,278 |
| Practice, for prompts and thresholds | 20 | 66 | 173 |
| Test, used once | 40 | 135 | 355 |

The texts are 40 to 90 word excerpts from English Wikipedia (June 2023). Two people count as different when they
have separate articles. Only people with a known year of death are included, so nobody in the data is alive.
No name appears in more than one split.

## Reproduce the results

Everything runs on a laptop CPU. No account, API key or GPU is needed. It was tested with Python 3.13 on Linux.
You also need a C++ compiler for `llama-cpp-python` and about 10 GB of disk space.

```bash
pip install -r requirements.txt
python -m namesakes.models                          # download the models (3.2 GB)
python run.py --methods one_folder all_separate embedding
python run.py --methods single_prompt agent         # about 50 minutes on 4 cores
```

The practice and test texts are in `data/`. TF-IDF, LSTM and BERT also need the training texts, which are rebuilt from Wikipedia:

```bash
python -m namesakes.wikipedia                       # streams 21 GB, keeps 0.7 GB
python -m namesakes.dataset
python run.py --methods tfidf lstm bert             # about 70 minutes on 4 cores
python -m namesakes.plot                            # chart and table
```

Run the tests with `python -m pytest`. Every folder and every reason the agent gave is saved in `results/`.

| File | What it does |
|---|---|
| `namesakes/agent.py` | The agent and the single prompt |
| `namesakes/baselines.py` | Text similarity methods and grouping |
| `namesakes/neural.py` | The LSTM and BERT models |
| `namesakes/metrics.py` | The scores |
| `namesakes/wikipedia.py`, `namesakes/dataset.py` | Build the data |
| `run.py` | Runs the methods and saves the results |

## Limitations

- Forty names is a small test, so differences of a few hundredths are uncertain. The intervals in the table show how much.
- Texts about one person come from one article. Texts from different sources would be harder to match.
- The model may already know the famous people from its training.
- One small language model was tested (Qwen3 4B). A larger one may need less checking, or check better.

## Background

The first version of this project, from 2023, trained LSTM and BERT models on news articles. It treated every name as
one person, so it never met two people with the same name. This version trains both ideas on real namesakes, in a compact rewrite.

## Licence

The code is under the MIT licence. The texts in `data/` come from [English Wikipedia](https://en.wikipedia.org) and are under
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), its licence at the date of the dump. The `person` field gives the title of the source article.
The models are [Qwen3 4B Instruct](https://hub.docker.com/r/ai/qwen3) and
[EmbeddingGemma](https://hub.docker.com/r/ai/embeddinggemma), each under its own licence.
