"""Privacy: does the synthetic table copy its training rows?

The idea: a generator that only learned the distribution should produce rows
that are as close to the real TRAIN rows as to real HOLDOUT rows (which it
never saw). If synthetic rows sit much closer to train than to holdout, the
generator has memorised training records.

Rows are encoded with TableEncoder (fitted on train) and compared with
Euclidean distances.

1. DCR (distance to closest record)
   - dcr_train_median: median distance from a synthetic row to its nearest train row
   - dcr_holdout_median: the same to the nearest holdout row
   - dcr_closer_to_train_share: share of synthetic rows closer to train than to holdout.
     About 0.5 means no sign of memorisation; close to 1 means copying.
     (train and holdout are subsampled to the same size, so 0.5 is the fair value)
   - exact_copy_share: synthetic rows that are identical to a train row
2. NNDR (nearest neighbour distance ratio): distance to the 1st / 2nd closest
   train row. Close to 0 means the synthetic row sits right on one real record.
3. Membership inference (simple distance attack): the attacker gets a mix of
   train rows (members) and holdout rows (non-members) and guesses "member"
   when a row is close to some synthetic row. mia_auc = 0.5 means the attack
   does no better than guessing.

Note on Adult: it has real duplicate rows, so a little copying is expected
even for a perfect generator. The real_holdout reference row shows this level.
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from .encode import TableEncoder, sample_rows


def privacy(train, holdout, synthetic, info, seed, max_rows=5000):
    n = min(len(train), len(holdout), max_rows)
    tr = sample_rows(train, n, seed)
    ho = sample_rows(holdout, n, seed)
    sy = sample_rows(synthetic, max_rows, seed)
    enc = TableEncoder(info).fit(train)
    T, H, S = enc.transform(tr), enc.transform(ho), enc.transform(sy)

    # 1. DCR
    d_train, _ = NearestNeighbors(n_neighbors=2).fit(T).kneighbors(S)
    d_hold = NearestNeighbors(n_neighbors=1).fit(H).kneighbors(S)[0][:, 0]
    dcr_train = d_train[:, 0]
    out = {"dcr_train_median": float(np.median(dcr_train)),
           "dcr_holdout_median": float(np.median(d_hold)),
           "dcr_closer_to_train_share": float(np.mean(dcr_train < d_hold) + 0.5 * np.mean(dcr_train == d_hold)),
           "exact_copy_share": float(np.mean(dcr_train < 1e-8))}

    # 2. NNDR (a tiny constant avoids dividing by zero when two train rows are identical)
    nndr = dcr_train / (d_train[:, 1] + 1e-12)
    out["nndr_median"] = float(np.median(nndr))

    # 3. Membership inference: closer to the synthetic data = more likely a member
    syn_nn = NearestNeighbors(n_neighbors=1).fit(S)
    d_members = syn_nn.kneighbors(T)[0][:, 0]
    d_non = syn_nn.kneighbors(H)[0][:, 0]
    labels = np.r_[np.ones(n), np.zeros(n)]
    out["mia_auc"] = float(roc_auc_score(labels, -np.r_[d_members, d_non]))
    return out
