import pickletools, zipfile, sys, collections
for path in sys.argv[1:]:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        pk = [n for n in names if n.endswith(".pkl")]
        others = collections.Counter(n.split("/")[1] if "/" in n else n for n in names if not n.endswith(".pkl"))
        found = collections.Counter()
        for n in pk:
            data = z.read(n)
            stack = []
            for op, arg, pos in pickletools.genops(data):
                if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                    stack.append(arg)
                if op.name == "GLOBAL":
                    found[arg.replace(" ", ".")] += 1
                elif op.name == "STACK_GLOBAL":
                    found[f"{stack[-2]}.{stack[-1]}"] += 1
        print(path.split("/")[-1], "pickles:", pk, "other entries:", dict(others))
        for g, c in sorted(found.items()): print("   ", g, c)
