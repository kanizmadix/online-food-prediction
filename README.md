# Online food order classification

The target is the survey's Output field. This dataset does not establish future purchases. Feedback and the duplicate target column are excluded. Repeated survey records are collapsed before splitting and rows with identical predictors stay together. Monthly income is consumed as the original text category. The notebook includes an editable prediction example. The model is educational and should not guide eligibility decisions.

## Reproduce the analysis

From this repository's root, use Python 3.11 and the bundled CSV.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python model.py
```

Training uses a fixed split and seed. Results describe one holdout on this dataset and can vary across library versions. No API key, external dataset or saved model is required for the Python run.


For the Python notebooks, install JupyterLab in the same environment and launch it from the repository root.

The seeded run achieved 68% accuracy on 56 holdout rows, below the 73% majority baseline. Treat this as a negative result. Do not use the prediction example to make decisions.
