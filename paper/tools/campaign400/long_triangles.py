"""Per converted piece: the share of its surface in long thin triangles (an edge over 4x the piece's median edge),
read with V8's own loader. usage: long_triangles.py V8 ROOT SUBSET OUT.json   (e.g. a converted Fantastic Breaks root, subset fantastic_breaks)"""
import dataclasses, json, sys
v8, root, subset, out = sys.argv[1:5]
sys.path[:0] = [v8 + "/src", v8]
import numpy as np
from reassembly.training import BreakingBadScenes, Config

config = dataclasses.replace(Config(), root=root, subsets=[subset], max_fragments=None)
data = BreakingBadScenes(config, "all", epoch_seed=0)
rows = []
for i in range(len(data.items)):
    obj, mode = data.items[i]
    name = data.catalog.objects[obj].name
    for k, mesh in enumerate(BreakingBadScenes.meshes(data, i)):
        v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
        e = np.linalg.norm(v[f] - v[np.roll(f, 1, axis=1)], axis=2)
        area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        long = e.max(1) > 4 * np.median(e)
        hub = int(np.bincount(f[long].ravel()).max()) if long.any() else 0
        rows.append({"object": name, "mode": mode, "piece": k, "vertices": len(v), "faces": len(f),
                     "long_faces": int(long.sum()), "long_area_share": float(area[long].sum() / area.sum()),
                     "fan_hub": hub})
json.dump(rows, open(out, "w"), indent=0)
share = np.array([r["long_area_share"] for r in rows])
print(f"{len(rows)} pieces of {len(data.items)} assemblies; long thin triangles cover >1% of the surface in "
      f"{(share > 0.01).sum()}, >5% in {(share > 0.05).sum()}, >20% in {(share > 0.2).sum()}")
for r in sorted(rows, key=lambda r: -r["long_area_share"])[:15]:
    print(f"  {r['object']} piece {r['piece']}: {r['long_area_share']:.1%} of the surface, {r['long_faces']} faces, fan hub in {r['fan_hub']}")
