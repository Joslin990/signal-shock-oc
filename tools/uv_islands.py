"""UV islands of a mesh: triangles connected through shared (position, uv) vertices."""
import numpy as np


def islands(mesh):
    P, U = mesh["pos"], mesh["uv"]
    key = np.concatenate([P.reshape(-1, 3).round(4), U.reshape(-1, 2).round(5)], 1)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    par = np.arange(vid.max() + 1)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for t in vid:
        r = find(t[0])
        for b in t[1:]:
            rb = find(b)
            if rb != r:
                par[rb] = r
    comp = np.array([find(t[0]) for t in vid])
    _, comp = np.unique(comp, return_inverse=True)
    return comp
