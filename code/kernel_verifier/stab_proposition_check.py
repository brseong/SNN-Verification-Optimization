#!/usr/bin/env python3
# usage: python stab_proposition_check.py <supplementary dir> <model name> ...   (run where data/ is reachable)
"""Per-neuron form of the proposition and its empirical effect.
(a) every first-layer neuron whose two hinge terms vanish (with a margin above the rounding slack) gets a point
    spike-time interval from the coupled bound, for every Delta <= D_tr; checked on every neuron of 1000 inputs.
(b) root certification at Delta = 2 as a function of the number k of first-layer neurons the penalty still charges."""
import sys, json, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import ttfs_kernel as tk, train_surrogate_ttfs as tr
torch.set_num_threads(2)
res = {}
for name in sys.argv[2:]:
    net = tk.load_net(f"{sys.argv[1]}/models_kernel/{name}/net.npz")
    x, _ = tk.load_times("mnist", "test", net.T)
    x = x[:1000]
    pred = net.predict(x)
    Kl, KU, KD = [t.double() for t in tr.stability_tables(net.T, net.beta, 2, net.cols[0], "cpu")]
    W1 = torch.as_tensor(net.W[0], dtype=torch.float64)
    Wp, Wn = W1.clamp(min=0), (-W1).clamp(min=0)
    mg = 2 * float(net.eps[0])
    c0 = Kl.shape[1]
    viol = 0; stable_total = 0; ks = []; cert = []
    for i in range(len(x)):
        s = torch.as_tensor(x[i])
        V = torch.einsum("nc,hn->hc", Kl[s], W1)                      # (H, c0)
        cross = V > net.theta
        t0 = torch.where(cross.any(-1), cross.double().argmax(-1), torch.full((V.shape[0],), c0)).long()
        unstable = torch.zeros(V.shape[0], dtype=torch.bool)
        for t in range(c0):
            a, b = KU[s][:, t], KD[s][:, t]
            up = torch.topk(Wp * a + Wn * b, 2, dim=-1).values.sum(-1)
            dn = torch.topk(Wp * b + Wn * a, 2, dim=-1).values.sum(-1)
            before, at = t < t0, t == t0
            unstable |= (before & (V[:, t] + up + mg > net.theta)) | (at & (V[:, t] - dn - mg <= net.theta))
        # (a) point intervals from the coupled bound for the stable neurons, Delta = 1, 2, both split regions
        for D in (1, 2):
            opts = net.options(x[i], D)
            P0 = net.W[0] @ net.Kl[0][x[i]]
            for A, B in net._splits(D, "split"):
                Smax, Smin = net._tables(opts, A, B, False, keep_all=False)
                lo = net._spike((P0 + Smax[A, B] + net.eps[0])[None])[0]
                hi = net._spike((P0 + Smin[A, B] - net.eps[0])[None])[0]
                st = ~unstable.numpy()
                viol += int((lo[st] != hi[st]).sum())
        stable_total += int((~unstable).sum())
        ks.append(int(unstable.sum()))
        cert.append(bool(all(net.root_certificate(x[i], int(pred[i]), d, True, "split") for d in (1, 2))))
    ks, cert = np.array(ks), np.array(cert)
    bins = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 10000)]
    table = {f"{a}-{b}": [int(((ks >= a) & (ks <= b)).sum()), int(cert[(ks >= a) & (ks <= b)].sum())] for a, b in bins}
    res[name] = {"layers": len(net.W), "violations": viol, "stable_neurons_checked": stable_total,
                 "unstable_mean": float(ks.mean()), "unstable_median": float(np.median(ks)), "certified": int(cert.sum()),
                 "by_unstable_count": table}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(f"{sys.argv[1]}/results/stab_proposition_check.json", "w"), indent=1)
