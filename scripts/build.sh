#!/usr/bin/env bash
# Build only in a dedicated, patched source tree prepared by prepare.py.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=${WORK:-"$root/work"}
src="$work/src"
out="$work/bin"
cuda=${CUDA_HOME:-/usr/local/cuda-12.9}
export PATH="$cuda/bin:$PATH"
jobs=${JOBS:-4}
mkdir -p "$out" "$work/build"
[[ "$work" == /* && "$work" != *" "* ]] || { echo "Use an absolute WORK path without spaces" >&2; exit 2; }
v="$root/kernels/vision"
n="$src/nano-gsq/engine/src/nemochonk"
g="$src/nano-gyro/engine"
b="$work/build/nano-gsq"
x="$work/build/nano-gyro"
flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70)
libs=(-L"$cuda/lib64/stubs" -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart -lcublas -lcublasLt -lculibos -lcudadevrt -lcudart_static -lrt -lpthread -ldl)
build_nano() {
    cmake -S "$n" -B "$b" "${flags[@]}" -DCMAKE_CUDA_FLAGS=-lineinfo
    cmake --build "$b" --target ncx -j "$jobs"
    cp "$b/ncx" "$out/strata-nemochonk-gsq"
}
build_gyro() {
    [[ -e "$b/ncx" ]] || build_nano
    cmake -S "$g/src/nemochonk" -B "$x" "${flags[@]}" -DCMAKE_CUDA_ARCHITECTURES=70-real -DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets
    cmake --build "$x" --target nemochonk_core nemochonk_dflash2 -j "$jobs"
    local o="$b/CMakeFiles/ncx.dir/ncx"
    local inc=(-I"$g/src/nemochonk" -I"$g/include" -I"$g" -I"$cuda/include" -I"$g/third_party/strata-ggml/ggml/include" -I"$g/third_party/strata-ggml/ggml/src" -I"$g/third_party/ggml")
    c++ -O3 -DNDEBUG -std=gnu++20 '-DNEMOCHONK_VERSION="0.1.96"' "${inc[@]}" -c "$g/src/nemochonk/nc_main.cpp" -o "$x/main.o"
    c++ -O3 -DNDEBUG -march=haswell -std=gnu++20 "${inc[@]}" -I"$n/ncx" -I"$n" -c "$root/kernels/gyro/vision.cpp" -o "$x/vision.o"
    objcopy --wildcard --localize-symbol='stbi_*' "$o/ncx_vision_img.cpp.o" "$x/image.o"
    c++ -O3 -DNDEBUG "$x"/{main,vision}.o "$o"/{pool.cu,hybridb.cpp,ncx_pack.cpp}.o "$x/image.o" "$b/libncx_zstd.a" "$x"/libnemochonk_{core,dflash2}.a "${libs[@]}" -o "$out/strata-nemochonk-gyro"
}
case "${1:-all}" in
    nano-gsq) build_nano ;;
    all|nano-gyro) build_nano; build_gyro ;;
    *) echo "Expected all, nano-gsq or nano-gyro" >&2; exit 2 ;;
esac
