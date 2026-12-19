import io, pickle, zipfile, sys, json
import numpy as np
class Inert:
    def __init__(self, *a, **k): self.args, self.state = a, None
    def __setstate__(self, s): self.state = s
class Shape:
    def __init__(self, storage, offset, size, *rest): self.size = tuple(size)
class R(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            import collections; return collections.OrderedDict
        if module == "torch._utils" and name.startswith("_rebuild_tensor"):
            return lambda storage, offset, size, *rest: Shape(storage, offset, size)
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *rest: data
        return type(f"{module}.{name}", (Inert,), {})
    def persistent_load(self, pid): return None
for path in sys.argv[1:]:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        st = R(io.BytesIO(z.read(name))).load()
    params = sum(int(np.prod(t.size)) for t in st["model"].values() if isinstance(t, Shape))
    cfg = dict(st["config"])
    print(path.split("/")[-1], "epoch", st["epoch"] + 1, "completed", st.get("completed"), "best", st.get("best_metric"), st.get("best"),
          "elapsed_h", round(st.get("elapsed", 0) / 3600, 2), "params", params, "history", len(st.get("history") or []))
    print("  keys:", sorted(st.keys()))
    print("  cfg:", {k: cfg[k] for k in sorted(cfg) if k in ("lr","min_lr_fraction","lr_schedule","warmup_fraction","epochs","steps_per_epoch","hidden_channels","schedule","segment_head","contact_radius","remesh_edge","augment_probability","remesh_probability","batch_size","seed","w_consistency","devices")})
