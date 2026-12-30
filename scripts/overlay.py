from pathlib import Path
import shutil
import subprocess as sp

def apply(root, src, key):
    tree = src / key
    def patch(name):
        sp.run(["git", "apply", "--whitespace=nowarn", str(root / "patches" / (name + ".patch"))], cwd=tree, check=True)
    patch(key)
    if key == "nano-gsq":
        n = tree / "engine/src/nemochonk"
        for folder in ("vision","ncx"):
            for f in (root / "kernels" / folder).iterdir():
                shutil.copyfile(f, n / "ncx" / f.name)
        cm = n / "CMakeLists.txt"
        text = cm.read_text()
        line = next(s for s in text.splitlines() if s.startswith("add_executable(ncx "))
        replacement = line.replace("ncx/ncx_vision_cpu.cpp", "ncx/pool.cu ncx/hybridb.cpp")
        assert replacement != line
        cm.write_text(text.replace(line, replacement) + """
set_source_files_properties(ncx/hybridb.cpp PROPERTIES COMPILE_OPTIONS "-O3;-march=haswell;-ffp-contract=off;-fno-math-errno")
set_source_files_properties(ncx/pool.cu PROPERTIES COMPILE_OPTIONS "-Xcompiler=-fPIC")
""")
