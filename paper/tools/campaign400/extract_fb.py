import zipfile, sys, os, re
zp, dest = sys.argv[1], sys.argv[2]
keep = re.compile(r"(model_b_\d+\.ply|model_r_\d+\.ply|meta_\d+\.npz)$")
with zipfile.ZipFile(zp) as z:
    members = [m for m in z.infolist() if not m.is_dir() and keep.search(m.filename)]
    for i, m in enumerate(members):
        name = os.path.normpath(m.filename)
        if name.startswith("..") or os.path.isabs(name): continue
        target = os.path.join(dest, name)
        if os.path.exists(target) and os.path.getsize(target) == m.file_size: continue
        z.extract(m, dest)
        if i % 50 == 0: print(i, len(members), flush=True)
print("done", len(members))
