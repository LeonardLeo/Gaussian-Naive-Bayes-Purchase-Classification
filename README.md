# Gaussian Naive Bayes

Gaussian Naive Bayes estimates the probability of a customer making a purchase from the distribution of age and estimated salary within each class. It assumes Gaussian feature distributions and conditional independence given the class.

## Data and evaluation

The included `Social_Network_Ads.csv` contains 400 records. Age and estimated salary are the inputs; `Purchased` is the binary target.

The data is split into 300 training and 100 test observations using a stratified split. Feature scaling is fitted within the model pipeline, including independently in each cross-validation fold. Ten-fold stratified cross-validation uses only the training set. The held-out test set is used to report accuracy, error rate, purchase-class precision and recall, and the confusion matrix.

## Usage

```bash
python -m pip install -r requirements.txt
python "naive bayes/Naive Bayes.py"
```

The scripts print evaluation metrics and display training and test decision regions in the original feature units.

Run `python -m unittest -v` to check the evaluation and plots.
