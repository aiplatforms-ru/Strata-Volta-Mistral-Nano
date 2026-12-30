#!/usr/bin/env python3
"""Build a local-only Strata API config from explicit user assets."""
import argparse
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
work = Path(os.environ.get("WORK", root / "work")).resolve()
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("profile", choices=["gsq", "gyro"])
p.add_argument("--model", type=Path, required=True)
p.add_argument("--tokenizer", type=Path, required=True)
p.add_argument("--draft", type=Path, required=True)
p.add_argument("--vision", type=Path)
p.add_argument("--expert-profile", type=Path)
p.add_argument("--port", type=int, default=8010)
p.add_argument("--check", action="store_true", help="Validate paths and API argument routing without starting a model")
terminal = work / "src/nano-gsq/terminal"
name = "nemochonk-volta"
def executable(profile):
    return "strata-nemochonk-" + profile

a = p.parse_args()
gyro = a.profile == "gyro"
os.umask(0o077)
if not 1024 <= a.port <= 65535:
    p.error("Choose a user TCP port")
def asset(path, directory=False):
    if path is None or not (path.is_dir() if directory else path.is_file()):
        p.error(f"Missing {'directory' if directory else 'file'}: {path}")
    return str(path.absolute())

model = asset(a.model)
tokenizer = asset(a.tokenizer, True)
for part in ("tokenizer.json", "vocab.json", "merges.txt"):
    asset(a.tokenizer / part)
engine = asset(work / "bin" / executable(a.profile))
if not os.access(engine, os.X_OK):
    p.error("Engine needs execute permission")
env = os.environ.copy()
env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
           STRATA_DATA_DIR=str(work / "state"), XDG_CACHE_HOME=str(work / "cache"),
           XDG_CONFIG_HOME=str(work / "config"), XDG_DATA_HOME=str(work / "data"),
           CUDA_CACHE_PATH=str(work / "cache/cuda"))
cuda = Path(env.get("CUDA_HOME", "/usr/local/cuda-12.9"))
env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(cuda / "lib64"), env.get("LD_LIBRARY_PATH")]))
run = work / "run" / f"{a.profile}-{a.port}"
run.mkdir(exist_ok=True, parents=True)
config = dict(exe=engine, cwd=str(run), log=str(run / "engine.log"), tokenizer=tokenizer,
              model_name=name, host="127.0.0.1", port=a.port, open_browser=False, reasoning_effort="high")
module = "serve.server"
sys.path.insert(0, str(terminal))
config.update(arch="nemochonk", backend="cuda", ctx=250000, mtp=True,
              sampling=dict(temperature=1.0, top_p=1.0, min_p=0.005))
env.update(NCXV_THREADS="24", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           PYTHONPATH=os.pathsep.join([str(terminal), str(terminal / "tools")]))
draft = asset(a.draft)
if gyro:
    args = ["--model", model, "--gpus", "1", "--parallel", "1", "--ctx", "250000", "--chunk", "2048",
            "--kv", "q8_0", "--kv-idx", "q8", "--kv-resident", "0", "--cpu-threads", "12",
            "--vram-reserve-gb", "0.46", "--temp", "1.0", "--top-p", "1.0", "--top-k", "0",
            "--min-p", "0.005", "--mtp", "1", "--mtp-gguf", draft, "--mtp-depth", "2",
            "--mtp-sample", "1", "--elastic", "1"]
    env.update(GYRO_GGUF=model, CUDA_MODULE_LOADING="EAGER", STRATA_PCIE_COLD_PREFILL="1", STRATA_NC_COLD_GPU="1",
               V70_XEON="1", V70_PIN="1", V70_IDX="1", V70_DP4A="3", V70_COMPACT="1", V70_FOLD="3",
               V70_STREAM_MIN="32", V70_MTP_FRONT="1", V70_PLAN="1", V70_SPREAD="1")
    if a.vision:
        args.extend(["--mmproj", asset(a.vision)])
    if a.expert_profile:
        import shutil
        copy = run / "working.eprof"
        seed = asset(a.expert_profile)
        if not a.check:
            shutil.copyfile(seed, copy)
        else:
            copy = Path(seed)
        args.extend(["--expert-profile", str(copy)])
else:
    if a.expert_profile:
        p.error("--expert-profile applies to Gyro")
    if not (a.model.name.lower().startswith("nemochonk") and "gsq-rco" in a.model.name.lower() and a.model.suffix.lower() == ".gguf"):
        p.error("Keep the original NemoChonk...GSQ-RCO...gguf filename for NCX detection")
    args = ["--model", model, "--ctx", "250000", "--kv", "q8_0", "--spec", "1", "--prefix-cache", "1",
            "--conversation-cache-mib", "2048", "--dmtp5", draft]
    config["nemochonk_dmtp5"] = draft
    if a.vision:
        config.update(nemochonk_vision=asset(a.vision), nemochonk_vision_device="cpu", nemochonk_vision_ram_gib=1.63)
    env.update(NCX_SPEC_SAMPLED="1", NCX_SPEC_MTP="1", NCX_GPU_SAMPLE="1", NCX_KV_TYPE="q8_0",
               NCX_POOL_OVERLAP="1", NCX_POOL_FUSE="1", NCX_F16_TRUNK="1",
               NCXV_REUSE="1", LAB_V70_INDEX="1", LAB_HEAP="1", LAB_V70_PAR="32768", LAB_PIN="1",
               XE_SHARE="1", XE_MIN="3", XE_WIDE="1", NCX_CPU_ITEMS="6", NCX_CPU_SPIN_US="650", IQ_RAM_MIB="0",
               IQ_STAGE="0", NCX_OVERLAP="0", IQ_SIDE="0", NCX_PP_LM_MAX="65536", NCX_PP_LM_FRAC="0.76",
               LAB_Q8="8", LAB_SCAN="16", LAB_W1="0", LAB_W2="1", LAB_DSA="3")
extra = []
config["args"] = args
from serve.nemochonk_kind import engine_args
actual = engine_args(config, exe=engine, announce=False)
if draft not in actual or (a.vision and asset(a.vision) not in actual):
    p.error("The frontend dropped draft or Vision arguments")
if a.check:
    import importlib.util
    if importlib.util.find_spec(module) is None:
        p.error("Run prepare.py first")
    print("Validated", executable(a.profile), module, "on loopback", a.port)
    sys.exit(0)
for key in ("STRATA_DATA_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "CUDA_CACHE_PATH"):
    Path(env[key]).mkdir(exist_ok=True, parents=True)
cfg = run / "config.json"
cfg.write_text(json.dumps(config, indent=2))
os.chdir(terminal)
os.execve(sys.executable, [sys.executable, "-B", "-m", module, "--engine", "strata",
           "--config", str(cfg), "--host", "127.0.0.1", "--port", str(a.port),
           "--no-api-key", *extra], env)
