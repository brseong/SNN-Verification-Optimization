#!/usr/bin/env python3
"""Machine check of the k-Clique reduction of Theorem 2 (Appendix A.2): one hidden layer, T = 5, beta = 1.

    python verify_np_clique.py [potential|strict|index]
        -> results/np_clique_check_potential.json, _strict.json, or np_clique_check.json (lowest-index rule)

Builds the network M_{G,k} of the proof and compares "G has a clique of size k" with non-robustness decided by
exhaustive enumeration of the clipped L1 ball of radius k (reference simulation Net.predict), for every labelled graph
on 2..5 vertices with 2 <= k <= min(n, 4) and 300 random graphs on 6 or 7 vertices with k in {2, 3, 4}; on a random
subset the branch-and-bound verifier is run as well.
Inputs: n vertex inputs at time 1, k+1 target drivers at time 1, k+1 inhibitor drivers at time 1.
Hidden: count c (weight 1/(k-0.5) from every vertex), one veto per non-edge (0.75 from both ends),
relay q (2 from every target driver), inhibitor h (2 from every inhibitor driver).
Outputs: 0 = target y (2 from q); 1 = attack a (2 from c, -3 from every veto and from h). Budget Delta = k.
Claim: not robust  <=>  G has a clique of size k."""
import itertools, json, os, random, sys
TIE = sys.argv[1] if len(sys.argv) > 1 else "potential"  # tie rule of the decision: 'potential', 'strict' or 'index'
import numpy as np
import ttfs_kernel as tk

def build(n, edges, k):
    non = [(u, v) for u, v in itertools.combinations(range(n), 2) if (u, v) not in edges]
    N = n + 2 * (k + 1)
    H = 1 + len(non) + 2
    W1 = np.zeros((H, N)); W2 = np.zeros((2, H))
    W1[0, :n] = 1.0 / (k - 0.5)
    for j, (u, v) in enumerate(non):
        W1[1 + j, u] = W1[1 + j, v] = 0.75
    q, h = 1 + len(non), 2 + len(non)
    W1[q, n:n + k + 1] = 2.0
    W1[h, n + k + 1:] = 2.0
    W2[0, q] = 2.0
    W2[1, 0] = 2.0; W2[1, 1:1 + len(non)] = -3.0; W2[1, h] = -3.0
    if TIE == "potential":
        import potential_rule
        return potential_rule.PotentialNet([W1, W2], T=5, beta=1.0, theta=1.0), N
    return tk.Net([W1, W2], T=5, beta=1.0, theta=1.0, tie=TIE), N

def shifts(N, D):
    out = [np.zeros(N, dtype=int)]
    def rec(i, rem, cur):
        for j in range(i, N):
            for m in range(1, rem + 1):
                for sg in (1, -1):
                    cur[j] = sg * m
                    out.append(cur.copy())
                    if rem - m > 0:
                        rec(j + 1, rem - m, cur)
                    cur[j] = 0
    rec(0, D, np.zeros(N, dtype=int))
    return np.array(out)

def has_clique(n, edges, k):
    return any(all((a, b) in edges for a, b in itertools.combinations(c, 2)) for c in itertools.combinations(range(n), k))

random.seed(0)
cases = 0; agree = 0; yes = 0; cache = {}
graphs = []
for n in range(2, 6):                       # every graph on 2..5 vertices
    pairs = list(itertools.combinations(range(n), 2))
    for mask in range(1 << len(pairs)):
        graphs.append((n, {p for b, p in enumerate(pairs) if mask >> b & 1}))
for _ in range(300):                        # random graphs on 6..7 vertices
    n = random.choice([6, 7]); p = random.choice([0.3, 0.5, 0.7])
    graphs.append((n, {e for e in itertools.combinations(range(n), 2) if random.random() < p}))
for n, edges in graphs:
    for k in range(2, min(n, 4) + 1):
        net, N = build(n, edges, k)
        s0 = np.ones(N, dtype=int)
        assert net.predict(s0)[0] == 0
        key = (N, k)
        if key not in cache:
            cache[key] = shifts(N, k)
        S = np.clip(s0 + cache[key], 0, 4)
        nr = bool((net.predict(S) != 0).any())
        cl = has_clique(n, edges, k)
        cases += 1; agree += int(nr == cl); yes += int(cl)
        if nr != cl:
            print("MISMATCH", n, sorted(edges), k, nr, cl)
print(f"cases {cases}, agree {agree}, with clique {yes}")
# cross-check a few with the complete search of the verifier and exact arithmetic
chk = 0
for n, edges in random.sample(graphs, 40):
    k = min(3, n) if n >= 3 else 2
    if k > n or k < 2: continue
    net, N = build(n, edges, k)
    s0 = np.ones(N, dtype=int)
    r = net.verify(s0, 0, k, use_bound=True)
    v = getattr(r, "verdict", r if isinstance(r, str) else str(r))
    cl = has_clique(n, edges, k)
    ok = (("not" in str(v)) == cl)
    chk += int(ok)
    if not ok: print("VERIFIER MISMATCH", n, sorted(edges), k, v, cl)
print("verifier cross-checks agreeing:", chk)
out = {"tie_rule": TIE, "instances": cases, "agree": agree, "with_clique": yes, "verifier_checks": 40, "verifier_agree": chk}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "np_clique_check" + ("" if TIE == "index" else "_" + TIE) + ".json"), "w"), indent=1)
