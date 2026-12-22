"""wsl_prog.py - programmatic weak supervision (label models), first-pass check (S). CPU (WeaSEL: small torch).

    python p3/wsl_prog.py --model snorkel     # snorkel snuba flyingsquid weasel
Task (derived from Crop36 labels, registry 14.10): Fashion crops only, binary - the first 5 Fashion classes in
sorted order vs the other 5. Features: Crop36 ResNet-18 512-d (data/crop36_r18.npz, p3/prep_p3feat.py), PCA 50.
Labelling functions (fixed, seed 777, the same for every model): 10 nearest-centroid voters, each on 20 random PCA
components with centroids from 15 random crops of a 100-crop labelled dev set; abstain when the centroid margin is
below its median on the dev set. Snuba builds its own heuristics from the dev set instead (that is its method).
Pipeline: label model -> soft labels for the unlabelled train crops with at least one vote -> end model (logistic
regression on the PCA features, sample-weighted by the soft labels) -> test accuracy.
Reference: the same pipeline with majority vote as the label model. Pass: test accuracy above it
(WeaSEL, trained end to end: also training loss decreased).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, finish, loss_decreased, make_run, seed  # noqa: E402

NOTES = {
    "snorkel": "Snorkel label model (Ratner et al. 2017/2019): conditionally independent LFs with per-LF accuracy and "
               "class balance, fitted by EM (Workshop: the snorkel package fits the same model by matrix completion)",
    "snuba": "Snuba (Varma & Re 2018): heuristics synthesised from the 100-crop dev set (depth-1 / depth-2 trees on "
             "1-2 PCA components, abstain threshold beta chosen by dev F1, selection by F1 and coverage diversity, "
             "10 heuristics), then the generative label model (EM)",
    "flyingsquid": "FlyingSquid (Fu et al. 2020): closed-form LF accuracies by the triplet method on non-abstaining "
                   "votes (mean over triplets), naive-Bayes posterior",
    "weasel": "WeaSEL (Cachay et al. 2021): encoder MLP on [LF votes, features] -> softmax LF weights (temperature "
              "1/sqrt(10)) -> soft labels; end model MLP; symmetric cross entropy, each side with a stop-gradient",
}


def lfs(Xd, yd, X, rng, n=10):
    """returns votes in {-1 (class 0), 0 (abstain), +1 (class 1)} for X, shape [N, n]."""
    out = []
    for _ in range(n):
        comps = rng.choice(X.shape[1], 20, replace=False)
        sub = rng.choice(len(Xd), 15, replace=False)
        xs, ys = Xd[sub][:, comps], yd[sub]
        if len(np.unique(ys)) < 2:
            ys = ys.copy()
            ys[0] = 1 - ys[0]
        c0, c1 = xs[ys == 0].mean(0), xs[ys == 1].mean(0)

        def vote(Z, c0=c0, c1=c1, comps=comps):
            d0 = ((Z[:, comps] - c0) ** 2).sum(1)
            d1 = ((Z[:, comps] - c1) ** 2).sum(1)
            return d0 - d1
        thr = np.median(np.abs(vote(Xd)))
        v = vote(X)
        out.append(np.where(np.abs(v) < thr, 0, np.sign(v)))
    return np.stack(out, 1).astype(int)


def em_label_model(L, iters=100):
    """binary Dawid-Skene with abstain: per-LF accuracy a_j, class prior; returns P(y=1) for each row."""
    pi, a = 0.5, np.full(L.shape[1], 0.7)
    for _ in range(iters):
        nz = L != 0
        l1 = np.log(pi) + (np.where(L == 1, np.log(a), np.where(L == -1, np.log(1 - a), 0))).sum(1)
        l0 = np.log(1 - pi) + (np.where(L == -1, np.log(a), np.where(L == 1, np.log(1 - a), 0))).sum(1)
        p = 1 / (1 + np.exp(l0 - l1))
        correct = np.where(L == 1, p[:, None], np.where(L == -1, 1 - p[:, None], 0))
        a = np.clip(correct.sum(0) / np.maximum(nz.sum(0), 1), 0.05, 0.95)
        pi = float(np.clip(p.mean(), 0.05, 0.95))
    return p, a


def majority(L):
    s = L.sum(1)
    return np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))


def flyingsquid(L):
    m = L.shape[1]
    acc = np.zeros(m)
    for i in range(m):
        ests = []
        for j in range(m):
            for k in range(j + 1, m):
                if len({i, j, k}) < 3:
                    continue
                def mom(u, v):
                    sel = (L[:, u] != 0) & (L[:, v] != 0)
                    return (L[sel, u] * L[sel, v]).mean() if sel.sum() > 10 else np.nan
                eij, eik, ejk = mom(i, j), mom(i, k), mom(j, k)
                if np.isnan([eij, eik, ejk]).any() or abs(ejk) < 1e-3:
                    continue
                ests.append(np.sqrt(abs(eij * eik / ejk)))
        acc[i] = np.clip((1 + np.mean(ests)) / 2 if ests else 0.6, 0.05, 0.95)   # E[l y] -> P(correct)
    w = np.log(acc / (1 - acc))
    s = (L * w).sum(1)
    return 1 / (1 + np.exp(-s)), acc


def snuba(Xd, yd, X, rng, n=10):
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import f1_score
    cands = []
    for d in range(1, 3):
        for _ in range(60):
            comps = rng.choice(Xd.shape[1], d, replace=False)
            t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xd[:, comps], yd)
            pd_ = t.predict_proba(Xd[:, comps])[:, 1]
            best = (-1, None)
            for beta in (0.0, 0.1, 0.2, 0.3, 0.4):
                v = np.where(np.abs(pd_ - 0.5) <= beta, 0, np.where(pd_ > 0.5, 1, -1))
                cov = v != 0
                if cov.sum() < 5:
                    continue
                f = f1_score(yd[cov], (v[cov] > 0).astype(int), zero_division=0)
                if f > best[0]:
                    best = (f, beta)
            if best[1] is not None:
                cands.append((best[0], comps, t, best[1]))
    cands.sort(key=lambda c: -c[0])
    chosen, covs = [], []
    for f, comps, t, beta in cands:                                    # F1 + diversity of dev coverage
        p = t.predict_proba(Xd[:, comps])[:, 1]
        cov = np.abs(p - 0.5) > beta
        if any((cov & c).sum() / max(1, (cov | c).sum()) > 0.8 for c in covs):
            continue
        chosen.append((comps, t, beta))
        covs.append(cov)
        if len(chosen) == n:
            break
    out = []
    for comps, t, beta in chosen:
        p = t.predict_proba(X[:, comps])[:, 1]
        out.append(np.where(np.abs(p - 0.5) <= beta, 0, np.where(p > 0.5, 1, -1)))
    return np.stack(out, 1).astype(int)


def end_model(X, p, Xte, yte):
    from sklearn.linear_model import LogisticRegression
    keep = np.abs(p - 0.5) > 1e-6
    X, p = X[keep], p[keep]
    Xa = np.concatenate([X, X])
    ya = np.concatenate([np.ones(len(X)), np.zeros(len(X))])
    w = np.concatenate([p, 1 - p])
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(Xa, ya, sample_weight=w)
    return float((clf.predict(Xte) == yte).mean()), int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    s = seed()
    m = a.model
    run = make_run(f"wsl_{m}", "WSL_A", "S-train" if m == "weasel" else "S-fit", a.max_min)
    try:
        z = np.load(DATA / "crop36_r18.npz")
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=NOTES[m])
    names = [str(c) for c in z["classes"]]
    fashion = sorted(i for i, c in enumerate(names) if len(c) > 1)
    pos = set(fashion[:5])
    from sklearn.decomposition import PCA
    tr_sel, te_sel = np.isin(z["y_train"], fashion), np.isin(z["y_test"], fashion)
    Ftr, Fte = z["f_train"][tr_sel].astype(np.float64), z["f_test"][te_sel].astype(np.float64)
    ytr = np.isin(z["y_train"][tr_sel], list(pos)).astype(int)
    yte = np.isin(z["y_test"][te_sel], list(pos)).astype(int)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    pca = PCA(50, random_state=0).fit((Ftr - mu) / sd)
    Xtr, Xte = pca.transform((Ftr - mu) / sd), pca.transform((Fte - mu) / sd)
    fix = np.random.default_rng(777)
    dev_i = fix.choice(len(Xtr), 100, replace=False)
    un_i = np.setdiff1d(np.arange(len(Xtr)), dev_i)
    Xd, yd, Xu = Xtr[dev_i], ytr[dev_i], Xtr[un_i]
    L = lfs(Xd, yd, Xu, np.random.default_rng(777))
    ref, _ = end_model(Xu, majority(L), Xte, yte)
    lf_acc = [float(((L[:, j] > 0) == ytr[un_i])[L[:, j] != 0].mean()) for j in range(L.shape[1])]
    notes = NOTES[m] + f"; {len(Xu)} unlabelled / {len(Xte)} test crops; given LFs: coverage " \
                       f"{(L != 0).mean():.2f}, accuracies {min(lf_acc):.2f}-{max(lf_acc):.2f}"
    rng = np.random.default_rng(s)
    if m == "snorkel":
        p, acc = em_label_model(L)
    elif m == "flyingsquid":
        p, acc = flyingsquid(L)
    elif m == "snuba":
        L2 = snuba(Xd, yd, Xu, rng)
        p, acc = em_label_model(L2)
        notes += f"; Snuba heuristics: {L2.shape[1]}, coverage {(L2 != 0).mean():.2f}"
    else:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        torch.manual_seed(s)
        lv = torch.from_numpy(np.stack([(L == -1), (L == 0), (L == 1)], 2).reshape(len(L), -1)).float()
        xf = torch.from_numpy(Xu).float()
        sv = torch.from_numpy(L).float()
        enc = nn.Sequential(nn.Linear(lv.shape[1] + xf.shape[1], 64), nn.ReLU(), nn.Linear(64, L.shape[1]))
        endm = nn.Sequential(nn.Linear(xf.shape[1], 64), nn.ReLU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(list(enc.parameters()) + list(endm.parameters()), 1e-3)
        temp = 1 / np.sqrt(L.shape[1])
        for step in range(a.steps):
            i = torch.from_numpy(rng.choice(len(xf), 256)).long()
            th = F.softmax(enc(torch.cat([lv[i], xf[i]], 1)) * temp, 1) * L.shape[1]
            pe = torch.sigmoid((th * sv[i]).sum(1))
            pm = torch.sigmoid(endm(xf[i])[:, 0])
            loss = F.binary_cross_entropy(pm, pe.detach()) + F.binary_cross_entropy(pe, pm.detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
        with torch.no_grad():
            pte = torch.sigmoid(endm(torch.from_numpy(Xte).float())[:, 0]).numpy()
        val = float(((pte > 0.5) == yte).mean())
        conv = loss_decreased(run)
        ok = conv and val > ref
        reason = "converged, above majority vote" if ok else ("no loss decrease" if not conv else
                                                              "not above majority vote")
        return finish(run, "pass" if ok else "fail", reason, "test accuracy (binary)", val, ref, notes)
    val, n_used = end_model(Xu, p, Xte, yte)
    run.log(0, lf_accuracy_est=[round(float(v), 3) for v in acc])
    ok = val > ref
    finish(run, "pass" if ok else "fail", "above majority vote" if ok else "not above majority vote",
           "test accuracy (binary)", val, ref, notes + f"; end model on {n_used} crops with votes")


if __name__ == "__main__":
    main()
