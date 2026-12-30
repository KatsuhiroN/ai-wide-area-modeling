r"""Static check of the generator scripts before a long build (a second instead of a failed run after ten minutes).

  python names_check.py <file.py or folder> ... [--build build.py]

Reports  1. names that are used but defined nowhere (typing errors, a missing import): these stop the build
         2. functions that no given file ever uses: written, but never hooked into build()
         3. with --build: modules of the folder that the build script never names: the part is missing in the model and nobody notices
Exit code 1 when something of kind 1 or 3 was found.  Names that arrive through "from x import *" are looked up in x when x is among the files; names
set through globals() or exec cannot be seen and may be reported wrongly."""
import sys, os, ast, builtins, symtable, re

def main():
    a = sys.argv[1:]; build = None
    if "--build" in a: i = a.index("--build"); build = a[i + 1]; del a[i:i + 2]
    if not a or a[0] in ("-h", "--help"): print(__doc__); sys.exit(0 if a else 2)
    F = []
    for p in a: F += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".py")) if os.path.isdir(p) else [p]
    S = {}; bad = 0; base = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__builtins__"}
    for f in F:
        t = open(f, encoding="utf-8-sig").read()
        try: S[f] = (t, ast.parse(t), symtable.symtable(t, f, "exec"))
        except SyntaxError as e: print("%s:%s  SYNTAX  %s" % (f, e.lineno, e.msg)); bad = 1
    mod = {os.path.splitext(os.path.basename(f))[0]: f for f in S}
    def top(f, seen=()):
        """names a module offers, star imports followed"""
        _, T, st = S[f]; G = {x.get_name() for x in st.get_symbols() if x.is_assigned() or x.is_imported() or x.is_namespace()}; far = []
        for n in ast.walk(T):
            if isinstance(n, ast.Global): G |= set(n.names)
            if isinstance(n, ast.ImportFrom) and n.names[0].name == "*":
                m = (n.module or "").split(".")[-1]
                if m in mod and mod[m] not in seen: g, r = top(mod[m], (*seen, f)); G |= g; far += r
                elif m not in mod: far.append(m)
        return G, far
    used = {}; defs = []
    for f, (t, T, st) in S.items():
        G, far = top(f); G |= base; miss = {}
        def go(q):
            for x in q.get_symbols():
                if x.is_global() and not x.is_local() and x.is_referenced() and x.get_name() not in G: miss.setdefault(x.get_name(), q)          # not is_local: symtable takes a function called "top" for the module
            for c in q.get_children(): go(c)
        for c in st.get_children(): go(c)
        for x in st.get_symbols():
            if x.is_referenced() and x.get_name() not in G: miss.setdefault(x.get_name(), None)
        if miss and not far:
            line = {n.id: n.lineno for n in reversed([n for n in ast.walk(T) if isinstance(n, ast.Name)])}
            for n, q in sorted(miss.items(), key=lambda v: line.get(v[0], 0)): print("%s:%s  UNDEFINED  %s%s" % (f, line.get(n, "?"), n, "  (in %s)" % q.get_name() if q else "")); bad = 1
        elif miss: print("%s  cannot be judged: star import of %s (%s)" % (f, ", ".join(sorted(set(far))), ", ".join(sorted(miss)[:8])))
        for n in ast.walk(T):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load): used[n.id] = 1
            elif isinstance(n, ast.Attribute): used[n.attr] = 1
            elif isinstance(n, ast.ImportFrom): used.update({k.name: 1 for k in n.names})
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 60: used[n.value] = 1                    # getattr(module, "name")
        defs += [(f, n.lineno, n.name) for n in T.body if isinstance(n, ast.FunctionDef)]
    for f, l, n in defs:
        if n not in used and n != "main": print("%s:%d  NEVER USED  %s()" % (f, l, n))
    if build:
        t = open(build, encoding="utf-8-sig").read()
        for m, f in sorted(mod.items()):
            if os.path.abspath(f) == os.path.abspath(build) or re.search(r"\b%s\b" % re.escape(m), t): continue
            if not any(re.search(r"^\s*(from|import)\b.*\b%s\b|import\w*\(\s*['\"]%s['\"]" % (re.escape(m), re.escape(m)), S[g][0], re.M) for g in S if g != f): print("%s  NOT IN THE BUILD: neither %s nor another module names it" % (f, os.path.basename(build))); bad = 1
    print("%d files checked%s" % (len(F), "" if bad else ": no undefined names")); sys.exit(bad)
if __name__ == "__main__": main()
