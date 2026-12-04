
import pandas as pd


CORPUS_PATH = "data/raw/corpus/corpus-00000-of-00001.parquet"

DOCUMENT_IDS = [
    "1606628",  # Ground truth
    "11360768",
    "28633594",
    "11748341",
    "8529693",
    "17450673",
    "7662395",
    "33740844",
    "1263446",
    "35714909",
    "37480103",
    "12779444",
    "25182647",
    "22815457",
    "30786800",
    "34544514",
    "5487448",
    "8842332",
    "33257464",
    "26611834",
]


def main():
    corpus = pd.read_parquet(CORPUS_PATH)

    corpus["_id"] = corpus["_id"].astype(str)

    documents = corpus[
        corpus["_id"].isin(DOCUMENT_IDS)
    ]

    for _, document in documents.iterrows():
        print("\n" + "=" * 80)
        print("DOCUMENT ID:", document["_id"])
        print("TITLE:", document["title"])
        print("TEXT:", document["text"][:1500])


if __name__ == "__main__":
    main()
