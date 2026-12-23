from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def pca(train, test, variance=0.95, quantile=0.99):
    X_train = np.nan_to_num(train[:, 1:])       # drop timestamp
    X_test = np.nan_to_num(test[:, 1:])

    # library: split and scale
    X_tr, X_val = train_test_split(X_train, test_size=0.2, shuffle=False)
    sc = StandardScaler().fit(X_tr)
    Z_tr = sc.transform(X_tr)

    # PCA from scratch: covariance matrix, then eigenvectors
    C = np.cov(Z_tr, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(C)
    order = np.argsort(eigvals)[::-1]           # largest first
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    # number of components for the chosen variance
    share = np.cumsum(eigvals) / eigvals.sum()
    k = np.searchsorted(share, variance, side="right") + 1
    V = eigvecs[:, :k]

    def score(X):
        Z = sc.transform(X)
        Z_hat = Z @ V @ V.T                     # compress, then rebuild
        return ((Z - Z_hat) ** 2).mean(axis=1)

    val_score, test_score = score(X_val), score(X_test)
    delta = np.quantile(val_score, quantile)
    pred = (test_score > delta).astype(int)
    print("components kept:", k)
    return pred, test_score, delta