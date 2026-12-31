"""Covariances are per trial. All multi-trial transformations are fitted inside the fold."""

import numpy as np
from scipy import signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

NAMES = ("linear", "rbf", "logistic", "lda", "forest")
CH32 = "F3 F4 F5 F6 F7 F8 FC1 FC2 FC3 FC4 FC5 FC6 FT7 FT8 C1 C2 C3 C4 C5 C6 T7 T8 CP3 CP4 CP5 CP6 TP7 TP8 P3 P4 P5 P6".split()
INNER = "F3 F4 FC1 FC2 FC3 FC4 C1 C2 C3 C4 CP3 CP4 P3 P4 P5 P6".split()
CH19 = "FP1 FP2 F7 F3 FZ F4 F8 T7 C3 CZ C4 T8 P7 P3 PZ P4 P8 O1 O2".split()
CH62 = "FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 OZ O2 CB2".split()


def model(name):
    if name in ("linear", "rbf"):
        return SVC(kernel=name, C=1, gamma="scale", class_weight="balanced")
    if name == "forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=31031,
            n_jobs=1,
        )
    if name == "logistic":
        return LogisticRegression(
            C=1, solver="lbfgs", class_weight="balanced", max_iter=2000
        )
    if name == "lda":
        return LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]
        )
    raise KeyError(name)


def prep(x, ch=CH32, start=149, length=500, band=(1, 30), labels=CH62):
    idx = [labels.index(k) for k in ch]
    a = x[:, idx, start : start + length].astype("float64")
    if a.shape[-1] != length or not np.isfinite(a).all():
        raise ValueError("Invalid window")
    a -= a.mean(1, keepdims=True)
    sos = signal.butter(4, band, fs=500, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, a, axis=-1)[:, :, ::2].copy()


def psd(x):
    if x.shape[2] != 250:
        raise ValueError("PSD requires 250 points")
    f, p = signal.welch(x, fs=250, nperseg=250, noverlap=0, window="hann")
    return np.hstack(
        [
            np.log(np.maximum(p[:, :, (f >= lo) & (f < hi)].mean(-1), 1e-12))
            for lo, hi in [(4, 8), (8, 13), (13, 31)]
        ]
    )


def cov(x):
    """Batched sklearn OAS formula, input [trial, channel, time]."""
    a = np.asarray(x, dtype=float)
    a = a - a.mean(-1, keepdims=True)
    _, p, n = a.shape
    sample = a @ a.transpose(0, 2, 1) / n
    mu = np.trace(sample, axis1=1, axis2=2) / p
    alpha = (sample**2).mean((1, 2))
    den = (n + 1) * (alpha - mu**2 / p)
    shrink = np.minimum(
        1, np.divide(alpha + mu**2, den, out=np.ones_like(mu), where=den > 0)
    )
    return (1 - shrink[:, None, None]) * sample + (shrink * mu)[:, None, None] * np.eye(
        p
    )


def spectral(a, exp=False):
    val, vec = np.linalg.eigh(a)
    if not exp and (val <= 0).any():
        raise ValueError("Non-positive definite covariance")
    if not np.isfinite(val).all():
        raise ValueError("Invalid matrix")
    f = np.exp(-val / 2) if exp else np.log(val)
    return (vec * f[..., None, :]) @ vec.swapaxes(-1, -2)


def project(C, logC, tr, te, testC=None):
    w = spectral(logC[tr].mean(0), True)
    z = np.concatenate([C[tr], (C if testC is None else testC)[te]])
    t = spectral(w @ z @ w)
    i, j = np.triu_indices(C.shape[-1])
    a = t[:, i, j] * np.where(i == j, 1.0, np.sqrt(2.0))
    return a[: len(tr)], a[len(tr) :]


def scale(a, b):
    sc = StandardScaler().fit(a)
    return sc.transform(a), sc.transform(b)


def predict(a, b, y, name="linear"):
    if name != "forest":
        a, b = scale(a, b)
    clf = model(name).fit(a, y)
    score = clf.predict_proba(b)[:, 1] if name == "forest" else clf.decision_function(b)
    return clf.predict(b), score, getattr(clf, "_gamma", None)
