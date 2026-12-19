import zipfile, sys, os
zp, dest, marker = sys.argv[1:4]
with zipfile.ZipFile(zp) as z:
    members = [m for m in z.infolist() if not m.is_dir()]
    for i, m in enumerate(members):
        name = os.path.normpath(m.filename)
        if name.startswith("..") or os.path.isabs(name):
            continue
        target = os.path.join(dest, name)
        if os.path.exists(target) and os.path.getsize(target) == m.file_size:
            continue
        z.extract(m, dest)
        if i % 20000 == 0:
            print(i, len(members), flush=True)
open(marker, "w").write("done\n")
print("done", len(members))
