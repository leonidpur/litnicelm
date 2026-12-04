# Fast Try: CUDA/cuBLAS

Use this path on a machine with an NVIDIA GPU and CUDA Toolkit. It creates only
local disposable files under ignored directories.

## 1. Install dependencies

Ubuntu/Debian common dependencies:

```bash
sudo apt install cmake g++ pkg-config libsentencepiece-dev
```

Install the NVIDIA CUDA Toolkit separately so `nvcc`, CUDA runtime, and cuBLAS
are visible to CMake.

The script checks for common dependencies and `nvcc`. It does not run `sudo apt
install` for you.

## 2. Run the CUDA/cuBLAS try script

From the repository root:

```bash
export LITNICELM_WORK_ROOT="$HOME/litnicelm-work"   # any writable directory
./scripts/try_cuda.sh
```

`LITNICELM_WORK_ROOT` is required (see [FOLDERS.md](FOLDERS.md)); the script
stops with a message when it is not set. Each `litnicelm` command also writes
its log to `$LITNICELM_WORK_ROOT/logs/<date>/`, as configured in
`conf/logging.yaml`.

The script will:

- create `data/local/abc.txt`
- create `conf/local/try_cuda.yaml`
- build the project
- verify `build/liblitnice_backend_cublas_plugin.so` exists
- train tokenizer artifacts
- tokenize the tiny corpus
- train one short CUDA/cuBLAS epoch
- run inference with the prompt `a b c `

## 3. Expected result

You should see build output, tokenizer/tokenization logs, one short training
run, and then generated text. The text is not expected to be useful; this is a
smoke test proving that the executable, CUDA/cuBLAS backend plugin, config
loading, tokenization, training, checkpointing, and inference path all work.

Generated files are local and ignored by git:

```text
data/local/
artifacts/local/
checkpoints/local/
journal/local/
conf/local/
```

## 4. Optional: cuDNN for fused attention

The `cudnn_flash` attention and the `max_fused` preset need cuDNN 9 and the
cudnn-frontend headers; without them the build still succeeds and those
variants are not offered (`litnicelm list_variants`). CMake looks in
`LITNICELM_CUDNN_ROOT` (default `~/.local/opt/cudnn-9.28.1-cu12`, holding
`include/` and `lib/`) and `LITNICELM_CUDNN_FRONTEND_INCLUDE` (default
`~/.local/opt/cudnn-frontend/include`).

The versions the published benchmarks used: cuDNN 9.28.1 for CUDA 12 from
NVIDIA's PyPI wheel, and cudnn-frontend 1.17.0:

```bash
python3 -m venv /tmp/cudnn-dl
/tmp/cudnn-dl/bin/pip download --no-deps nvidia-cudnn-cu12==9.28.1.4 -d /tmp/cudnn-dl
python3 -m zipfile -e /tmp/cudnn-dl/nvidia_cudnn_cu12-9.28.1.4-*.whl /tmp/cudnn-dl/wheel
mkdir -p ~/.local/opt/cudnn-9.28.1-cu12
cp -r /tmp/cudnn-dl/wheel/nvidia/cudnn/include /tmp/cudnn-dl/wheel/nvidia/cudnn/lib \
  ~/.local/opt/cudnn-9.28.1-cu12/
for f in ~/.local/opt/cudnn-9.28.1-cu12/lib/*.so.9; do ln -sf "$(basename "$f")" "${f%.9}"; done
git clone --depth 1 --branch v1.17.0 https://github.com/NVIDIA/cudnn-frontend \
  ~/.local/opt/cudnn-frontend
```

Then configure (or reconfigure) the build. CMake prints
`cuDNN: .../libcudnn.so (fused causal attention enabled)`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

For other locations pass `-DLITNICELM_CUDNN_ROOT=<dir>` and
`-DLITNICELM_CUDNN_FRONTEND_INCLUDE=<dir>/include`. The plugin finds
`libcudnn.so` at run time through its RPATH.
