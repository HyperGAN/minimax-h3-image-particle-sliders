"""Merge native MiniMax H3 Image RAWs from its original FP4 image runner."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json

MODEL = "h3-image"
MODEL_ID = "MiniMaxAI/MiniMax-H3-Image"
REVISION = "5f90473023975e6271b0ed1dd84c4e88e4bbc6d3"
PROFILE = "MiniMax-H3-Image-original50-refiner2-bnb0502-FP4-BF16-routed128x4-r8-v1"
IDENTITY = {"repository": MODEL_ID, "revision": REVISION, "precision_profile": PROFILE,
            "native_adapter_sha256": "c137ad62703fb780b09c381d185cf8cfdac80400317d0d251be0397072aeb9b4"}
# The FP4 constructor iterates model.named_modules(). The transformer registers
# the token refiner before the main blocks, so it owns the first eight branches.
TARGETS = tuple(f"{prefix}.{i}.attn.{proj}" for prefix, count in (
    ("token_refiner.refiner_blocks", 2), ("transformer_blocks", 50))
    for i in range(count) for proj in ("to_q", "to_k", "to_v", "to_out.0"))


def _identity(model):
    if (not isinstance(model, dict)
            or any(model.get(k) != IDENTITY[k] for k in ("repository", "revision", "precision_profile"))
            or model.get("native_sources", {}).get("native_adapter.py") != IDENTITY["native_adapter_sha256"]):
        raise ValueError("MiniMax H3 Image needs the matching original native FP4 image identity")


SINGLE = "minimax-h3-image-native-fp4-v1"


def _raw_state(path):
    from particle_sliders.inference import read_inference
    packet = read_inference(path)  # Native schema, tensor inventory and packet digest.
    spec = packet["specification"]
    if spec["backend"] != "minimax-h3-image-native095" or packet["selection"] != "raw":
        raise ValueError("Expected an original MiniMax H3 Image FP4 RAW")
    _identity(spec["identity"]["model"])
    return packet["network"]


def single_state(path):
    """Load a native RAW or its self-describing tensor-only equivalent."""
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import load_file
    try:
        with safe_open(str(path), framework="pt") as artifact:
            metadata = artifact.metadata() or {}
    except SafetensorError:
        state = _raw_state(path)
    else:
        if (metadata.get("format") != SINGLE or json.loads(metadata.get("identity", "null")) != IDENTITY
                or json.loads(metadata.get("targets", "null")) != list(TARGETS)):
            raise ValueError("Unknown MiniMax H3 Image FP4 single-slider format")
        state = load_file(str(path))
    if set(state) != {f"weights.{i}" for i in range(1 + 18 * len(TARGETS))}:
        raise ValueError("Incomplete native FP4 adapter")
    return state


def export_slider(raw, path):
    """Convert an original RAW to one portable native slider and verify every tensor."""
    import torch
    from safetensors.torch import save_file
    from particle_slider_merging.routed_union import validate
    from tempfile import TemporaryDirectory
    destination = Path(path)
    if destination.suffix != ".safetensors":
        raise ValueError("Expected a .safetensors destination")
    state = _raw_state(raw)
    validate(_blocks(state))
    with Path(raw).open("rb") as file:
        raw_hash = hashlib.file_digest(file, "sha256").hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        candidate = Path(temp) / "candidate.safetensors"
        save_file(state, str(candidate), metadata={
            "format": SINGLE, "identity": json.dumps(IDENTITY), "targets": json.dumps(TARGETS), "raw_sha256": raw_hash,
        })
        replay = single_state(candidate)
        if any(not torch.equal(value, replay[key]) for key, value in state.items()):
            raise ValueError("Native H3 slider tensor round-trip failed")
        destination.hardlink_to(candidate)
    return {"path": str(destination), "source_sha256": raw_hash, "tensor_count": len(state), "projections": len(TARGETS)}


def _blocks(state):
    from particle_slider_merging.routed_union import RoutedSource
    branches = tuple(tuple(state[f"weights.{1 + 18*i + k}"] for k in range(18))
                     for i in range(len(TARGETS)))
    return RoutedSource(state["weights.0"], branches)


def _native(path):
    return _blocks(single_state(path))


def merge(request):
    from particle_slider_merging.routed_union import write
    if request["model"] != MODEL:
        raise ValueError("MiniMax H3 Image model mismatch")
    return write(request, identity=IDENTITY, targets=TARGETS, read_native=_native)


@contextmanager
def attached_merge(runtime, path):
    """Yield the scale context for denoise_with_gains on an existing FP4 runtime."""
    from particle_slider_merging.routed_union import attach
    _identity(runtime.model_identity)
    if tuple(runtime.adapter.names) != TARGETS:
        raise ValueError("MiniMax H3 Image FP4 target order mismatch")
    with runtime.adapter.scaled(0.), attach(runtime.transformer, path, model=MODEL,
                                            identity=IDENTITY, targets=TARGETS) as union:
        yield union
