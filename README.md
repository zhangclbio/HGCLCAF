# HGCLCAF

Code and data for lncRNA–disease association prediction.

- `dataset1/`, `dataset2/`: code and input data for each dataset.
- `LDA_data/` in each folder: association and similarity matrices, name lists, and the data-preparation script.
- `requirements.txt`: dependency versions.

## Run

Using Python 3.10, install dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

For Dataset 2, first extract `LDA_data/LFS.zip` to produce `LDA_data/LFS.txt`.

Inside `dataset1/` or `dataset2/`, run:

```bash
python LDA_data/Create_independent_set.py
python main_experiments.py
```
