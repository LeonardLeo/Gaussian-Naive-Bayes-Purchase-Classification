# Gaussian Naive Bayes

A probabilistic approach to customer purchase classification using age and estimated salary. Gaussian Naive Bayes estimates the class probabilities from the distribution of each feature within the purchase and non-purchase groups.

## Data and evaluation

The `Social_Network_Ads.csv` dataset contains 400 observations, split into 300 training and 100 test records. The target is `Purchased` (0 or 1).

The script reports accuracy, error rate, class-0 precision and recall, and ten-fold cross-validation accuracy. Training and test decision regions are plotted with Matplotlib.

## Usage

```bash
python -m pip install numpy pandas matplotlib scikit-learn
cd "naive bayes"
python "Naive Bayes.py"
```

*June 2022 | Machine learning fundamentals. The historical code standardises features before the split, so its evaluation is exploratory rather than an independent performance estimate.*
