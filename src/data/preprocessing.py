import numpy as np
from sklearn.preprocessing import StandardScaler


def scale(train, test):
    """Drop the timestamp column, fill gaps with 0, scale using training data only."""
    X_train = np.nan_to_num(train[:, 1:])
    X_test = np.nan_to_num(test[:, 1:])
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)
