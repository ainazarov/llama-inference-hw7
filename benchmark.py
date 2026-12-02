"""Measure a running llama-server. Only the Python 3 standard library is required."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Barrier, Event
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen


# (name, number of input tokens, number of output tokens, requests in flight)
CASES = [
    ("base", 100, 128, 1),
    ("long", 2048, 128, 1),
    ("gen512", 100, 512, 1),
    ("c2", 100, 128, 2),
    ("c3", 100, 128, 3),
]


def post(url, payload):
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        return urlopen(request, timeout=600)
    except HTTPError as exc:
        raise RuntimeError(f"{url}: HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc


def make_prompts(url):
    def tokenize(text, add_special):
        with post(url + "/tokenize", {"content": text, "add_special": add_special}) as resp:
            return json.load(resp)["tokens"]

    records = [
        f"Reading {day}: north station recorded {10 + day % 13} degrees at sunrise "
        f"and {12 + day % 16} degrees at noon."
        for day in range(1, 301)
    ]
    prefix = tokenize("Station log:\n" + "\n".join(records), True)
    suffix = tokenize("\nSummarize the daily observations and describe the trend.\nSummary:", False)
    # Pass IDs to /completion directly so string boundaries cannot change the token count.
    prompts = {}
    for length in {case[1] for case in CASES}:
        tokens = prefix[:length - len(suffix)] + suffix
        if len(tokens) != length:
            raise ValueError(f"Cannot construct a {length}-token prompt")
        prompts[length] = tokens
    return prompts


def rss_reader(pid):
    if sys.platform.startswith("linux"):
        path = Path(f"/proc/{pid}/status")

        def linux_rss():
            for line in path.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024  # KiB to MiB
            raise RuntimeError(f"VmRSS missing from {path}")

        return linux_rss

    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                *((name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"
                )),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD,
        ]

        def windows_rss():
            handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                info = Counters()
                info.cb = ctypes.sizeof(info)
                if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(info), info.cb):
                    raise ctypes.WinError(ctypes.get_last_error())
                return info.WorkingSetSize / (1024 ** 2)
            finally:
                kernel.CloseHandle(handle)

        return windows_rss

    raise RuntimeError("RSS sampling requires a Windows or Linux server on the client host")


def stream_request(url, prompt, target, slot, reuse, barrier):
    payload = dict(prompt=prompt, n_predict=target, temperature=0, seed=42,
                   ignore_eos=True, stream=True, return_tokens=True,
                   cache_prompt=reuse, id_slot=slot)
    barrier.wait(timeout=60)
    started = perf_counter()
    first = last = final = None
    emitted = 0
    with post(url + "/completion", payload) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            now = perf_counter()
            part = json.loads(line[5:])
            if "error" in part:
                raise RuntimeError(f"Inference failed: {part['error']}")
            if part.get("stop"):
                final = part
                finished = now
                break
            tokens = part.get("tokens", [])
            if tokens:
                if first is None:
                    first = now
                last = now
                emitted += len(tokens)

    if final is None or emitted != target or final["tokens_predicted"] != target:
        raise RuntimeError(f"Incomplete stream for slot {slot}: received {emitted}/{target} tokens")
    if final.get("id_slot", slot) != slot or final.get("truncated"):
        raise RuntimeError(f"Incorrect slot or truncated input in slot {slot}")
    n_input = len(prompt)
    evaluated = final["timings"]["prompt_n"]
    if (final["tokens_evaluated"] != n_input or not 0 <= evaluated <= n_input
            or (not reuse and evaluated != n_input)):
        raise RuntimeError(f"Unexpected prompt accounting for slot {slot}: "
                           f"expected {n_input}, evaluated {evaluated}, "
                           f"reported {final['tokens_evaluated']}")
    tpot = (last - first) * 1000 / (target - 1)
    return started, finished, dict(
        slot=slot, input_tokens=n_input, output_tokens=emitted,
        prompt_eval_tokens=evaluated, cached_tokens=n_input - evaluated,
        ttft_ms=(first - started) * 1000, tpot_ms=tpot,
        latency_ms=(finished - started) * 1000, output_tps=1000 / tpot,
    )


def measure_batch(url, prompt, target, concurrency, reuse, read_rss):
    stop = Event()
    peak = read_rss()
    barrier = Barrier(concurrency)

    def sample_rss():
        nonlocal peak
        while not stop.wait(0.05):
            peak = max(peak, read_rss())

    # A separate future propagates sampling errors even when inference succeeds.
    with ThreadPoolExecutor(max_workers=concurrency + 1) as pool:
        sampler = pool.submit(sample_rss)
        try:
            workers = [pool.submit(stream_request, url, prompt, target, slot, reuse, barrier)
                       for slot in range(concurrency)]
            results = [worker.result() for worker in workers]
        finally:
            stop.set()
            sampler.result()
    peak = max(peak, read_rss())
    starts, ends, rows = zip(*results)
    if max(starts) >= min(ends):
        raise RuntimeError("Requests in the batch did not overlap")
    wall = max(ends) - min(starts)
    for row in rows:
        row.update(batch_wall_ms=wall * 1000, batch_tps=target * concurrency / wall,
                   rss_peak_mib=peak, concurrency=concurrency)
    return rows


def save_config(path, config, rows):
    """Atomically replace only this configuration after its full grid succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with lock.open("x"):
        pass
    tmp = None
    try:
        existing = []
        if path.exists():
            existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as fp:
            tmp = Path(fp.name)
            for row in existing:
                if row["config"] != config:
                    print(json.dumps(row), file=fp)
            for row in rows:
                print(json.dumps(row), file=fp)
        os.replace(tmp, path)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--pid", required=True, type=int, help="llama-server PID on the client host")
    parser.add_argument("--config", required=True, help="unique label for this engine/model setup")
    parser.add_argument("--out", type=Path, default=Path("results/raw.jsonl"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("--repeats must be at least 3")
    url = args.url.rstrip("/")
    prompts = make_prompts(url)
    read_rss = rss_reader(args.pid)
    # Warm the decode path. The first measured request re-evaluates its full prompt.
    measure_batch(url, prompts[100], 128, 1, False, read_rss)
    rows = []
    for case, length, target, concurrency in CASES:
        tokens = prompts[length]
        digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        for repeat in range(1, args.repeats + 1):
            batch = measure_batch(url, tokens, target, concurrency, repeat > 1, read_rss)
            for row in batch:
                row.update(config=args.config, case=case, repeat=repeat, prompt_sha256=digest)
                rows.append(row)
            print(f"{args.config} {case} {repeat}/{args.repeats}: "
                  f"{batch[0]['batch_tps']:.2f} tok/s", flush=True)
    save_config(args.out, args.config, rows)


if __name__ == "__main__":
    main()
