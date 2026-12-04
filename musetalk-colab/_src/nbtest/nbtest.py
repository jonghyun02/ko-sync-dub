"""Run the notebook's code cells top to bottom like Jupyter would, skipping GPU/install cells.

%%writefile cells are written to disk, %%bash cells (installs, model download) are skipped,
get_ipython().system(...) runs through bash. Fakes for TTS/MuseTalk are wired up by run.sh.
"""
import json
import subprocess
import sys
import traceback

from IPython.display import display

nb = json.load(open(sys.argv[1], encoding="utf-8"))
codes = []
for c in nb["cells"]:
    if c["cell_type"] == "code":
        s = c["source"]
        codes.append("".join(s) if isinstance(s, list) else s)


class FakeIPython:
    def system(self, cmd):
        print("[system]", cmd)
        r = subprocess.run(cmd, shell=True, executable="/bin/bash")
        print("[system rc]", r.returncode)


ns = {"get_ipython": lambda: FakeIPython(), "display": display, "__name__": "__main__"}
SKIP = {0: "GPU check (nvidia-smi)"}
for i, src in enumerate(codes):
    head = src.split("\n", 1)[0]
    if i in SKIP:
        print(f"\n##### cell {i}: SKIP ({SKIP[i]})")
        continue
    if head.startswith("%%writefile"):
        path = head.split()[1]
        open(path, "w", encoding="utf-8").write(src.split("\n", 1)[1])
        print(f"\n##### cell {i}: wrote {path}")
        continue
    if head.startswith("%%bash"):
        print(f"\n##### cell {i}: SKIP %%bash ({src.splitlines()[3][:60] if len(src.splitlines()) > 3 else ''})")
        continue
    print(f"\n##### cell {i}: exec")
    try:
        exec(compile(src, f"<cell {i}>", "exec"), ns)
    except Exception:
        traceback.print_exc()
        print(f"!!!!! cell {i} FAILED")
        sys.exit(1)
print("\nALL CELLS OK")
