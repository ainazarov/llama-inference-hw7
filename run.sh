#!/usr/bin/env bash
# Run on the Linux/WSL host of a local Docker daemon.
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-"runs/$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p models "$(dirname "$out")"
mkdir "$out"
image=ghcr.io/ggml-org/llama.cpp@sha256:748b8561f64c23e7314af553d51d072831822e4856c75abac3647e5988fdb366
repo=https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec
for quant in Q4_K_M Q8_0; do
    file=SmolLM2-360M-Instruct-${quant}.gguf
    if [[ ! -f models/$file ]]; then
        curl -fLsS --retry 3 "$repo/$file" -o "models/$file.part.$$"
        mv "models/$file.part.$$" "models/$file"
    fi
done
(cd models && sha256sum -c - <<'HASHES'
2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2  SmolLM2-360M-Instruct-Q4_K_M.gguf
c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b  SmolLM2-360M-Instruct-Q8_0.gguf
HASHES
)
docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
gpu=(--gpus all)
if [[ -c /dev/dxg && -d /usr/lib/wsl/lib ]]; then
    gpu=(--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro
         -e LD_LIBRARY_PATH=/usr/lib/wsl/lib:/app:/usr/local/cuda/lib64)
fi
{
    date -u
    uname -srmo
    . /etc/os-release && echo "$PRETTY_NAME"
    lscpu | grep -E '^CPU\(s\):|^Model name:|^Thread\(s\) per core:|^Core\(s\) per socket:'
    grep MemTotal /proc/meminfo
    docker version --format 'Docker {{.Server.Version}}'
    python3 --version
    echo "$image"
    docker run --rm "${gpu[@]}" "$image" --version
    docker run --rm "${gpu[@]}" "$image" --list-devices
    if [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
        /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    elif command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    fi
    sha256sum models/*.gguf
} > "$out/environment.txt" 2>&1
container=
stop_server() {
    if [[ -n "$container" ]]; then
        docker logs "$container" > "$out/$label.log" 2>&1 || true
        docker rm -f "$container" >/dev/null
        container=
    fi
}
trap stop_server EXIT
run_config() {
    label=$1
    local model="SmolLM2-360M-Instruct-$2.gguf"
    local args=(-m "/models/$model" -ngl "$3" -np 3 -c 12288 -t 8 -tb 8
                -b 512 -ub 512 -fa on -ctk f16 -ctv f16 --cache-ram 0 -lv 4)
    container=$(docker run -d "${gpu[@]}" -p 127.0.0.1::8080 -v "$PWD/models:/models:ro" "$image" "${args[@]}")
    local url="http://$(docker port "$container" 8080/tcp)"
    for ((i=0; i<120; i++)); do
        curl -fs "$url/health" >/dev/null && break
        [[ $(docker inspect -f '{{.State.Running}}' "$container") == true ]] || break
        sleep 1
    done
    curl -fsS "$url/health" >/dev/null
    local pid
    pid=$(docker inspect -f '{{.State.Pid}}' "$container")
    [[ $(cat "/proc/$pid/comm") == llama-server ]]
    printf '%s %s\n' "$label" "${args[*]}" >> "$out/environment.txt"
    python3 benchmark.py --url "$url" --pid "$pid" --config "$label" --out "$out/raw.jsonl"
    stop_server
}
run_config GPU-Q4 Q4_K_M all
run_config CPU-Q4 Q4_K_M 0
run_config GPU-Q8 Q8_0 all
python3 report.py --input "$out/raw.jsonl" --out "$out"
