# Household poverty classification in Rwanda

**When a model misses households living in poverty, does class weighting help it rank households more accurately, or does it just change which predictions cross the threshold?**

This project compares logistic regression with and without balanced class weights, Gaussian Naive Bayes and a small neural network. A baseline predicts the training prevalence for every observation. The analysis runs locally on an authorised copy of Rwanda’s EICV7 household poverty file.

## Three decisions behind the experiment

1. **Keep survey clusters together.** Neighbouring households may share characteristics. A grouped split holds out 20% of clusters and checks that no cluster appears on both sides.
2. **Exclude shortcuts.** The models use household size, province and area of residence. Spending, welfare categories and poverty lines are excluded because they could reveal how the label was assigned. Preprocessing is fitted on training rows only.
3. **Separate ranking from classification.** At a fixed threshold of 0.5, compare missed positives and false alarms. Then compare average precision across thresholds. A model can detect more positive cases at one cutoff without improving its ability to rank them.

## Run the comparison

Use Python 3.12. Keep the survey file outside the repository. No survey records or derived scores are distributed here.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py /path/to/CS_EICV7_poverty_file.dta
```

The script prints precision, recall, average precision and counts of false positives and false negatives. Precision is reported as zero when no positive predictions are made.

## Interpretation

This is a single unweighted holdout experiment. Its metrics cannot estimate national poverty prevalence or establish eligibility for assistance. A follow-up experiment could choose thresholds on separate validation clusters and compare recall at the same false-positive budget.

[Review the evaluation code](evaluate.py) · [See the Python dependencies](requirements.txt)
