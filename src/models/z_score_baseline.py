import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def zscore_baseline(train, test, quantile=0.99):
    """Return test predictions, test scores and the threshold."""

    X_train = np.nan_to_num(train[:, 1:])      # drop timestamp
    X_test = np.nan_to_num(test[:, 1:])
    
    X_tr, X_val = train_test_split(X_train, test_size=0.2, shuffle=False)

    sc = StandardScaler()
    sc.fit(X_tr)                               # training part only

    val_score = np.abs(sc.transform(X_val)).max(axis=1)
    test_score = np.abs(sc.transform(X_test)).max(axis=1)

    # val_score = np.abs(sc.transform(X_val)).min()(axis=1)
    # test_score = np.abs(sc.transform(X_test)).min()(axis=1)

    delta = np.quantile(val_score, quantile)   # from validation only
    pred = (test_score > delta).astype(int)
    return pred, test_score, delta