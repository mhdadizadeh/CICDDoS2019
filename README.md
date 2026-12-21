# CIC-DDoS2019 traffic classification

An offline data-mining project that evaluates a decision tree on labeled network flows from CIC-DDoS2019. It supports binary classification (benign or attack) and multiclass classification (benign or a labeled attack family). It works with CSV captures and produces per-class metrics and a confusion matrix.

## Run the example

From a checkout with Python 3.11, set up a virtual environment and run the synthetic example.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py --train examples/train.csv --test examples/test.csv --mode binary
```

The example verifies the workflow on invented values. Its accuracy says nothing about performance on CIC-DDoS2019.

## Evaluate two captures

Download the CSV data from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ddos-2019.html). Choose one training CSV and one independent evaluation CSV from separate captures. Keep the files outside version control. Each CSV needs a header, a `Label` column and compatible flow features. Binary mode requires benign and attack labels in the training capture. Multiclass mode needs at least two training classes.

```sh
python evaluate.py --train data/train.csv --test data/test.csv --mode multiclass
```

The JSON report lists the feature columns, row counts, label order, evaluation-only labels, accuracy and per-class precision, recall and F1. Confusion matrix rows are actual labels and columns are predicted labels. A supervised model cannot predict a class absent from training. The report lists any such classes explicitly.

Feature selection and median imputation are fitted using training data. The evaluator excludes known direct identifiers, ports, timestamps and capture-specific fields from features. Missing and infinite numeric values use the training median. The evaluator checks that the two paths refer to different files. The person selecting the captures is responsible for preventing overlapping flows or capture sessions and for matching feature definitions.

Use a bounded pair of captures or prepare representative subsets per capture if memory is constrained. CSVs are read into memory. For comparisons between models, hold the evaluation capture fixed and report class support alongside accuracy. This project evaluates labeled data offline. It has no live capture or enforcement component.

## Notebook

Open [CICDDoS2019.ipynb](CICDDoS2019.ipynb) for a walkthrough that uses the same evaluator as the command line.

```sh
python -m pip install -r requirements-notebook.txt
jupyter lab
```

## Dataset credit

CICDDoS2019 is provided by the Canadian Institute for Cybersecurity at the University of New Brunswick. The official download page lists the dataset and paper citation requirements. Cite it and the accompanying paper when using the data.

I. Sharafaldin, A. H. Lashkari, S. Hakak and A. A. Ghorbani, “Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy,” 2019 International Carnahan Conference on Security Technology (ICCST), DOI [10.1109/CCST.2019.8888419](https://doi.org/10.1109/CCST.2019.8888419).

## Development

```sh
python -m pip install -r requirements.txt pytest
python -m pytest -q
```
