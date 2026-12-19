"""Train per-loop and shared SAEs on cached loop updates and report own versus cross FVU.

Reproduces the first row of Table 1 in Li et al. (arXiv 2612.21288) for Ouro-1.4B:
FVU 0.262 on an SAE's own loop, 0.500 on the other loops (32,768 features, K = 64,
about 31,100 steps of 4,096 vectors).

    python scripts/sae_repro.py --train runs/cache/ouro-1.4b/train --heldout runs/cache/ouro-1.4b/heldout \\
        --features 32768 --k 64 --steps 31100 --out runs/sae/ouro-1.4b

Each loop's update is standardised with that loop's own mean and scale, for training
and for evaluation alike (Section 3.2 of the paper): "cross" asks whether another
loop's standardised updates lie in the same directions, not whether they have the
same mean and size.

Anything smaller than the paper's settings is a pilot. The output records the settings
so a pilot cannot be mistaken for the reproduction.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from looped_interp.models import pick_device
from looped_interp.sae import Standardizer, TopKSAE, train_sae


def open_cache(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    n, T = meta["n_vectors"], meta["n_loops"]
    arrs = [np.load(os.path.join(path, f"updates_loop{k}.f16.npy"), mmap_mode="r") for k in range(T)]
    return meta, n, arrs


def fit_standardizer(arr, n, chunk=262144) -> Standardizer:
    """Exact mean and root-mean-square entry of the centred data, in two chunked passes."""
    s = torch.zeros(arr.shape[1], dtype=torch.float64)
    for i in range(0, n, chunk):
        s += torch.from_numpy(np.asarray(arr[i : i + chunk], dtype=np.float32)).double().sum(0)
    mean = (s / n).float()
    sq = 0.0
    for i in range(0, n, chunk):
        x = torch.from_numpy(np.asarray(arr[i : i + chunk], dtype=np.float32)) - mean
        sq += x.double().pow(2).sum().item()
    scale = torch.tensor((sq / (n * arr.shape[1])) ** 0.5, dtype=torch.float32)
    return Standardizer(mean, scale)


def sampler(arrs, stds, n, loops, device, seed):
    """Random standardised batches, drawn evenly from the given loops."""
    rng = np.random.default_rng(seed)

    def sample(b):
        parts = []
        per = -(-b // len(loops))
        for k in loops:
            idx = np.sort(rng.integers(0, n, size=per))
            x = torch.from_numpy(np.asarray(arrs[k][idx], dtype=np.float32)).to(device)
            parts.append(stds[k](x))
        return torch.cat(parts)[:b]

    return sample


@torch.no_grad()
def fvu_on(sae: TopKSAE, arr, n, std: Standardizer, device, chunk=32768) -> float:
    num, s, sq, cnt = 0.0, None, 0.0, 0
    for i in range(0, n, chunk):
        x = std(torch.from_numpy(np.asarray(arr[i : i + chunk], dtype=np.float32)).to(device))
        num += (x - sae(x)[0]).pow(2).sum().item()
        xc = x.cpu().double()                         # MPS has no float64
        s = xc.sum(0) if s is None else s + xc.sum(0)
        sq += xc.pow(2).sum().item()
        cnt += x.shape[0]
    den = sq - (s.pow(2).sum().item() / cnt)          # sum |x - mean|^2
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--features", type=int, default=32768)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--steps", type=int, default=31100)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--which", default="per,shared", help="per, shared, or both")
    ap.add_argument("--reuse", action="store_true",
                    help="load an SAE already saved in --out instead of training it again")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = pick_device()
    meta, n, arrs = open_cache(args.train)
    hmeta, hn, harrs = open_cache(args.heldout)
    T = meta["n_loops"]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    stds = [fit_standardizer(arrs[k], n) for k in range(T)]
    print(f"standardisers fitted in {time.time() - t0:.0f}s; scale per loop {[round(s.scale.item(), 4) for s in stds]}", flush=True)
    kw = dict(n_features=args.features, k=args.k, steps=args.steps, batch=args.batch, seed=args.seed,
              device=device, log_every=max(1, args.steps // 10))
    res = {"model": meta["model"], "n_loops": T, "n_train_vectors_per_loop": n, "n_heldout_vectors_per_loop": hn,
           "features": args.features, "k": args.k, "steps": args.steps, "batch": args.batch, "seed": args.seed,
           "paper_settings": args.features == 32768 and args.k == 64 and args.steps >= 31000 and args.batch == 4096
                             and meta["n_docs"] >= 16000,
           "standardizer_scale": [s.scale.item() for s in stds]}

    def save(name, sae):
        torch.save({"state": sae.state_dict(), "k": sae.k, "n_features": args.features, "d": meta["d_model"],
                    "mean": [s.mean for s in stds], "scale": [s.scale for s in stds]},
                   os.path.join(args.out, f"{name}.pt"))

    def saved(name):
        """The SAE saved under ``name`` by an earlier run with the same settings, or None."""
        path = os.path.join(args.out, f"{name}.pt")
        if not (args.reuse and os.path.exists(path)):
            return None
        ck = torch.load(path, map_location="cpu")
        if (ck["n_features"], ck["k"], ck["d"]) != (args.features, args.k, meta["d_model"]):
            raise SystemExit(f"{path} was trained with different settings; remove it or drop --reuse")
        if any(abs(a.item() - b.scale.item()) > 1e-6 for a, b in zip(ck["scale"], stds)):
            raise SystemExit(f"{path} was trained on differently standardised data; remove it or drop --reuse")
        sae = TopKSAE(ck["d"], ck["n_features"], ck["k"])
        sae.load_state_dict(ck["state"])
        print(f"reusing {path}", flush=True)
        return sae.to(device).eval()

    if "per" in args.which:
        per = []
        for k in range(T):
            sae = saved(f"per_loop{k}")
            if sae is None:
                t = time.time()
                print(f"training SAE on loop {k + 1}", flush=True)
                sae = train_sae(sampler(arrs, stds, n, [k], device, args.seed + k), **kw)
                save(f"per_loop{k}", sae)
                print(f"  done in {time.time() - t:.0f}s, dead features {sae.n_dead_at_end}", flush=True)
            per.append(sae)
        M = [[fvu_on(per[i], harrs[j], hn, stds[j], device) for j in range(T)] for i in range(T)]
        own = sum(M[i][i] for i in range(T)) / T
        cross = sum(M[i][j] for i in range(T) for j in range(T) if i != j) / (T * T - T)
        res["fvu_per_loop_sae[train_loop][eval_loop]"] = [[round(v, 4) for v in r] for r in M]
        res["fvu_own"], res["fvu_cross"] = round(own, 4), round(cross, 4)
        res["paper"] = {"fvu_own": 0.262, "fvu_cross": 0.500}
        print(json.dumps({k: res[k] for k in ("fvu_per_loop_sae[train_loop][eval_loop]", "fvu_own", "fvu_cross")}), flush=True)

    if "shared" in args.which:
        t = time.time()
        shared = saved("shared")
        if shared is None:
            print("training shared SAE on all loops", flush=True)
            shared = train_sae(sampler(arrs, stds, n, list(range(T)), device, args.seed + 100), **kw)
            save("shared", shared)
        res["fvu_shared_sae[eval_loop]"] = [round(fvu_on(shared, harrs[j], hn, stds[j], device), 4) for j in range(T)]
        print(f"  done in {time.time() - t:.0f}s; FVU per loop {res['fvu_shared_sae[eval_loop]']}", flush=True)

    res["seconds"] = round(time.time() - t0)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
