"""One row per essay from the discourse-level PERSUADE 2.0 file.
Usage: python src/prepare_data.py path/to/persuade_corpus_2.0_train.csv[.gz]"""
import sys, pandas as pd
from common import COLS
d = pd.read_csv(sys.argv[1], usecols=COLS, low_memory=False).drop_duplicates("essay_id_comp")
d.to_csv("data/essays.csv", index=False)
print(len(d), "essays written to data/essays.csv")
