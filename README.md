# Strata Volta | Mistral 5 Nano

[Русский](README.ru.md) · [Measurements](#bench) · [MIT](LICENSE)

Run Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview) on one 16 GiB Tesla V100. Each engine has its own expert kernels and drafting path. Both use a 250,000-token limit, Q8_0 KV and an optional hybrid V100 + Xeon image encoder.

| Weights | Executable | Profile |
|---|---|---|
| GSQ-RCO IQ3_S | `strata-nemochonk-gsq` | NCX, DMTP5, AVX2, prefix checkpoints for messages, tool calls and images. Original and Abliterated use this same binary. |
| Gyro-M Fast | `strata-nemochonk-gyro` | Volta v9, rotated experts, MTP depth 2, 2048-token chunks. Tested with Abliterated weights. |

This is an independent source distribution from AI Platforms. The scripts fetch specific Strata commits, apply the included patches and build on your host. Obtain compatible model files separately under their own licenses.

## Build on Linux

Reference system - Ubuntu 24.04 x86_64, GCC 13, CMake 3.28, Python 3.12, CUDA Toolkit 12.9 (sm_70), Tesla V100-SXM2 16 GiB, Xeon E5-2673 v3 (AVX2, 12C/24T), 64 GiB RAM. The reference process had a 48 GiB memlock limit (50331648 KiB). Check with `ulimit -l` if page locking fails.

Install the NVIDIA driver and CUDA toolkit first. Use a fresh checkout with no spaces in the path.

```bash
sudo apt install git build-essential cmake ninja-build binutils python3-venv
git clone https://github.com/aiplatforms-ru/Strata-Volta-Mistral-Nano.git
cd Strata-Volta-Mistral-Nano
export CUDA_HOME=/usr/local/cuda-12.9
python3 scripts/prepare.py
JOBS=4 bash scripts/build.sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r work/src/nano-gsq/terminal/requirements.txt
bash scripts/verify.sh
```

For a single variant, pass `nano-gsq` or `nano-gyro` to both prepare.py and build.sh. Pass the corresponding executable name to verify.sh. After changing patches use a new absolute `WORK` for every command and adjust the requirements path. If you have local clones named after the keys in revisions.json, use `python scripts/prepare.py --offline /path/to/clones`.

## Model files and local API

Keep the original NemoChonk...GSQ-RCO...gguf name so the frontend recognizes NCX. Switch between Original and Abliterated by changing only the model path. Gyro takes a separate GGUF drafter. Use the Strata tokenizer directory and the matching .strata Vision pack. The NCX frontend labels the hybrid path cpu because it enters through the CPU interface. Check the V100+Xeon encode line in the runtime log to confirm GPU participation.

Replace example paths with your files. Run one command with `--check` to validate paths and frontend selection, then remove that flag to start. Omit `--vision` and its path for text only.

```bash
A="$PWD/models"
python scripts/serve.py gsq --check \
  --model "$A/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf" \
  --draft "$A/NemoChonk-Nano-95B-A7B-DMTP5.strata" \
  --tokenizer "$A/tokenizer" --vision "$A/NemoChonk-Nano-95B-A7B-Vision.strata"

python scripts/serve.py gyro --check \
  --model "$A/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf" \
  --draft "$A/mtp-Nano-95B-A7B-Q6_K.gguf" \
  --tokenizer "$A/tokenizer" --vision "$A/NemoChonk-Nano-95B-A7B-Vision.strata"
```

Default temperature 1.0, top_p 1.0, min_p 0.005. For Gyro, `--expert-profile FILE` seeds a working copy on startup. The profile is optional. The shared Vision implementation needs both NCX and Gyro objects to build the Gyro executable. The build script handles this dependency.

The API listens on loopback without authentication. Keep the port local. Stop with Ctrl+C before switching profiles. Logs and generated configuration stay under `work/run/`.

```bash
curl -fsS http://127.0.0.1:8010/v1/models
curl -fsS http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-volta","messages":[{"role":"user","content":"Write a Python gcd function."}],"max_tokens":512}'
```

## Frontend tests without model weights

Run from the repository root with the virtual environment active. 52 image handling and NCX protocol tests passed. The grid comparison needs the optional mistral-common reference implementation.

```bash
python -m pip install 'mistral-common[image]==1.9.1'
(cd work/src/nano-gsq/terminal && python -B -m unittest serve.test_nemochonk_{kind,images,images_followup,ncx_protocol})
```

<a id="bench"></a>
## Reference results

29 December 2026. Temperature 1, top_p 1, min_p 0.005, reasoning off. Rates in tokens/s. Three Python and three SQL requests with a 448-token limit. Code throughput is total generated tokens divided by total decoding time. The long test read a fresh document, checked three markers, processed an image and reused the prefix for coding. Vision columns show encoder time in seconds, excluding the answer.

| Profile | Input | Prefill | Code | Code at 249k | Vision 840x476 | Vision 1204x1204 |
|---|---:|---:|---:|---:|---:|---:|
| GSQ-RCO Original | 249210 | 1013.75 | 90.90 | 80.76 | 1.387 | 5.810 |
| GSQ-RCO Abliterated | 249210 | 1013.13 | 91.22 | 80.12 | 1.502 | 5.851 |
| Gyro-M Fast Abliterated | 249164 | 928.78 | 87.99 | 73.16 | 1.251 | 5.763 |

These are historical tuning runs. Throughput varies with the prompt, memory bandwidth, PCIe link, cache state and MTP acceptance. The build check verifies library resolution, SM70 kernels and frontend imports. It does not measure throughput or validate weight compatibility.

## Source and attribution

- `nano-gsq` - [Niko1221/Strata @ 464a7bde8c](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c)
- `nano-gyro` - [grogroningem-code/Strata @ da38ca388c](https://github.com/grogroningem-code/Strata/tree/da38ca388c54519733395940ab27ce3f36c58a20)

Upstream copyright and license terms are preserved. See [LICENSE](LICENSE), [NCX](licenses/NemoChonk.md), [Gyro](licenses/NemoChonk-Gyro.md) and the notices in the downloaded source trees.
