"""Standalone V06 baseline. Run with the unmodified vLLM-Omni Stage 2 on one GPU.

Workload and measurement boundaries follow the equal-length control from
https://github.com/vllm-project/vllm-omni/issues/13454 (voice_setup_bench.py).
This is a local experiment, not a deployment change.
"""

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter, OrderedDict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import normalize_ref_audio  # noqa: E402
from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import CausalVocoder, MiniCPMO55Code2Wav  # noqa: E402
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs  # noqa: E402

SETTINGS = dict(
    silence_prefix=True,
    flow_steps=10,
    flow_fp16=True,
    cache_setup=True,
    cuda_graphs=True,
    hift_fp16=True,
    warmup_variable_chunks=False,
    stream_block_frames=13,
    first_flush_min=8,
)
CUTS = (0, 13, 25, 50, 75, 100, 125, 150)


def memory():
    gc.collect()
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}


def count_calls(owner, method, counts):
    original = getattr(owner, method)

    def counted(*args, **kwargs):
        counts[method] += 1
        return original(*args, **kwargs)

    return patch.object(owner, method, counted)


def render(voc, path, codes):
    previous = None
    chunks = []
    for start, end in zip(CUTS, CUTS[1:]):
        final = end == CUTS[-1]
        audio, state = voc.decode(
            SimpleNamespace(
                previous=previous,
                prompt_wav=path,
                tokens=codes[start:end],
                last_chunk=final,
                tts_is_last_chunk=final,
            )
        )
        previous = SimpleNamespace(token2wav=state)
        chunks.append(audio)
    pcm = torch.cat(chunks)
    if not pcm.numel() or not torch.isfinite(pcm).all().item() or not pcm.abs().max().item():
        raise RuntimeError("Missing, nonfinite or silent PCM")
    return pcm.numel()


def run(model, out):
    out.mkdir(parents=True, exist_ok=False)
    assets = model / "assets"
    torch.manual_seed(13382)
    np.random.seed(13382)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if rev != (ROOT / "V06/base.sha").read_text().strip():
        raise RuntimeError("The baseline requires the pinned commit in V06/base.sha")
    subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--", "vllm_omni"], cwd=ROOT, check=True)
    info = {
        "upstream": rev,
        "checkpoint": (model / "revision.txt").read_text().strip(),
        "gpu": torch.cuda.get_device_name(),
        "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "torch_build": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "packages": {
            name: version(name)
            for name in ("vllm", "torch", "torchaudio", "transformers", "minicpmo-utils", "onnxruntime", "numpy")
        },
        "settings": SETTINGS,
        "runtime_prompt_cache_size": 4,
        "setup_capacity": 1,
        "seed": 13382,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    graphs = {}
    init = UnitGraphs.__init__

    def register(instance, name, limit):
        init(instance, name, limit)
        graphs[name] = instance

    def graph_counts():
        return {name: len(g._graphs) for name, g in graphs.items()}

    with patch.object(UnitGraphs, "__init__", register):
        voc = CausalVocoder(assets / "token2wav_causal_vocoder", **SETTINGS)
    dec = voc.decoder
    wave, sr = sf.read(assets / "ref_audio_en.wav", dtype="float32")
    wave = normalize_ref_audio(wave, sr, target_sr=16000)
    refs = {}
    for i, label in enumerate("AB"):
        x = wave[: 6 * 16000].copy()
        if len(x) != 96000:
            raise RuntimeError("Expected six seconds of reference audio")
        x[0] += (i + 1) * 1e-4  # V05 uses two content hashes of one recording.
        refs[label] = torch.from_numpy(x)
    codes = torch.tensor(dec._prepare_prompt(str(assets / "ref_audio_zh.wav"))[0][0].tolist())
    if codes.numel() < CUTS[-1]:
        raise RuntimeError(f"Need 150 codes, got {codes.numel()}")
    dec.cache.clear()
    if voc._setup is not None:
        raise RuntimeError("Warmup did not evict its setup")
    stage = MiniCPMO55Code2Wav.__new__(MiniCPMO55Code2Wav)
    torch.nn.Module.__init__(stage)
    stage._batched_turn = False
    stage._runtime_prompts = OrderedDict()
    stage._request_prompt_keys = {}
    stage._runtime_prompt_cache_size = 4
    stage.backend = voc
    counts = Counter()
    starts = []
    start_turn = voc._start_turn

    def timed_start(decoder, prompt):
        torch.accelerator.synchronize()
        start = time.perf_counter_ns()
        start_turn(decoder, prompt)
        torch.accelerator.synchronize()
        starts.append((time.perf_counter_ns() - start) / 1e6)

    base = memory()
    before_graphs = graph_counts()
    rows = []
    with (
        tempfile.TemporaryDirectory() as tmp,
        (out / "turns.jsonl").open("x", buffering=1) as log,
        count_calls(dec, "_prepare_prompt", counts),
        count_calls(dec.flow, "setup_cache", counts),
        patch.object(voc, "_start_turn", timed_start),
        torch.inference_mode(),
    ):
        stage._runtime_prompt_dir = SimpleNamespace(name=tmp)
        for index, label in enumerate("AB" * 6, 1):
            counts.clear()
            starts.clear()
            key, entry = stage._materialize_runtime_prompt(refs[label], 16000)
            samples = render(voc, entry.path, codes)
            stage._trim_runtime_prompts()
            (ms,) = starts
            row = dict(
                turn=index,
                reference=label,
                prompt_key=key,
                setup_ms=ms,
                samples=samples,
                encode_calls=counts["_prepare_prompt"],
                setup_calls=counts["setup_cache"],
            )
            rows.append(row)
            print(json.dumps(row), file=log)
        held = memory()
        for key, entry in list(stage._runtime_prompts.items()):
            stage._evict_runtime_prompt(key, entry)
        after = memory()
    latencies = [row["setup_ms"] for row in rows]
    summary = {
        "turns": len(rows),
        "encode_hits": sum(r["encode_calls"] == 0 for r in rows),
        "setup_hits": sum(r["setup_calls"] == 0 for r in rows),
        "setup_ms_p50": float(np.percentile(latencies, 50)),
        "setup_ms_p95": float(np.percentile(latencies, 95)),
        "graphs_start": before_graphs,
        "graphs_end": graph_counts(),
        "startup_bytes": base,
        "before_evict_bytes": held,
        "after_evict_bytes": after,
        "before_evict_delta_mib": {k: (held[k] - base[k]) / 2**20 for k in base},
        "after_evict_delta_mib": {k: (after[k] - base[k]) / 2**20 for k in base},
        "all_prompts_evicted": not stage._runtime_prompts and not dec.cache and voc._setup is None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if (
        len({r["prompt_key"] for r in rows}) != 2
        or not summary["all_prompts_evicted"]
        or summary["encode_hits"] != 10
        or summary["setup_hits"] != 0
    ):
        raise RuntimeError("Baseline differs from the V05 control. Inspect turns.jsonl.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="New directory for raw timings and metadata")
    args = parser.parse_args()
    run(args.model.resolve(), args.output)
