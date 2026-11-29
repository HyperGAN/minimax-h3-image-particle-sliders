"""Studio JSON sampler for the operator's qualified original, streamed FP4 image runtime."""
from contextlib import nullcontext, redirect_stdout
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .merge import MODEL, REVISION, SINGLE, attached_merge, single_state, _identity


def _json(path):
    return json.loads(Path(path).read_text())


def _checked(record):
    path = Path(record["path"])
    with path.open("rb") as stream:
        if path.stat().st_size != record["bytes"] or hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Original H3 runtime input changed: {path.name}")
    return path


def _runtime(options):
    import minimax_h3_image_sliders as product

    plan = _json(options["native_plan"])
    source = _json(_checked(plan["source_manifest"]))
    bound = _json(_checked(plan["reference"]))
    _identity(bound["native_model"])
    if source["conditioning_manifest"] != bound["conditioning_manifest"]:
        raise ValueError("H3 conditioning and base model differ")
    cache = _checked(bound["conditioning_manifest"])
    archive = _json(_checked(plan["fp4_archive"]))
    if archive["native_model"] != bound["native_model"]:
        raise ValueError("H3 FP4 archive revision mismatch")
    qualification = _json(_checked(plan["streamed_qualification"]))
    proof = _json(_checked(qualification["original_RAW8_six_step"]))
    if not proof["byte_exact"] or proof["expected"] != proof["actual"]:
        raise ValueError("The original H3 six-step FP4 archive must be qualified")

    # Native product sources and bitsandbytes/diffusers in this plan are from
    # the operator's installed execution cohort, isolated from the core CLI.
    native = _checked(_json(cache)["identity"]["native_helper_source"]).parent
    if str(native) not in product.__path__:
        product.__path__.append(str(native))
    sys.path[:0] = plan["python_paths"]
    from original_fp4_projection import install
    install(_json(_checked(plan["aligned_projection"])))
    from disk_fp4_image_model import DiskFP4ImageModel
    from .native_cache import ConditioningCache
    return plan, source, bound, archive, DiskFP4ImageModel, ConditioningCache(cache.parent)


def _conditioning(cache, prompt, device, check):
    from .native_cache import ConditioningCache
    from .native_encode import run

    if hashlib.sha256(prompt.encode()).hexdigest() in cache.document["rows"]:
        return cache.embedding(prompt)
    identity = cache.document["identity"]
    with TemporaryDirectory(prefix="h3-prompt-") as tmp:
        root = Path(tmp)
        manifest = root / "prompts.json"
        manifest.write_text(json.dumps(dict(schema="h3-image-five-literal-prompt-manifest-v1",
            model_revision=REVISION, entries=[{"prompt": prompt}])))
        args = SimpleNamespace(device=str(device), prompts_file=manifest, conditioning_cache=root / "conditioning",
                               output=root / "output", text_encoder_dir=_checked(identity["text_encoder_config"]).parent,
                               tokenizer_dir=_checked(identity["tokenizer_config"]).parent,
                               processor_dir=_checked(identity["processor_config"]).parent)
        run(args, check)
        return ConditioningCache(args.conditioning_cache).embedding(prompt)


def sample(request, *, check_only=False):
    if request["model"] != MODEL:
        raise ValueError("The H3 image sampler requires h3-image")
    options = request["options"]
    plan, source, bound, archive, open_runtime, cache = _runtime(options)
    if check_only:
        return {"ready": True}

    import torch
    from safetensors import SafetensorError, safe_open
    from diffusers import AutoencoderKLMiniMaxH3Image
    from .native_pipeline import prepare_noise, denoise, decode_image

    scene = request["scene"]
    gain = request["strength"]
    if type(gain) not in (float, int) or not math.isfinite(gain):
        raise ValueError("A finite H3 slider strength is required")
    if scene.get("negative_prompt") or scene.get("modality", "image") != "image":
        raise ValueError("The original H3 image PDD pipeline accepts one positive image prompt")
    from .contract import RequestPlan
    specification = RequestPlan(scene["prompt"], width=scene["width"], height=scene["height"], seed=scene["seed"])
    device = torch.device(options.get("device", "cuda:0"))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The original H3 image pipeline requires an admitted CUDA device")
    cap = plan["caps"]
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., cap["allocator_GiB"] * 2**30 / total), device)

    def check(*_):
        import psutil
        if (torch.cuda.mem_get_info(device)[0] < cap["global_GPU_floor_GiB"] * 2**30
                or psutil.virtual_memory().available < cap["host_floor_GiB"] * 2**30):
            raise RuntimeError("H3 shared GPU or host memory reserve reached")

    check()
    with torch.inference_mode():
        embedding = _conditioning(cache, specification.prompt, device, check)
        noise = prepare_noise(embedding, device=device, height=specification.height, width=specification.width,
                              generator=torch.Generator(device=device).manual_seed(specification.seed))
        runtime = open_runtime(bound["native_model"], archive, model_dir=source["model_dir"],
                               seed=source["seed"], device=device, check=check)
        try:
            adapter = request.get("adapter")
            controller = nullcontext(runtime.adapter)
            if adapter:
                from particle_slider_merging.routed_union import FORMAT
                try:
                    with safe_open(str(adapter), framework="pt") as header:
                        format_name = (header.metadata() or {}).get("format")
                except SafetensorError:
                    format_name = None
                if format_name == FORMAT:
                    controller = attached_merge(runtime, adapter)
                elif format_name in (SINGLE, None):
                    runtime.network.load_state_dict(single_state(adapter), strict=True)
                else:
                    raise ValueError("Unknown H3 slider archive")
            with controller as control, control.scaled(gain if adapter else 0.):
                latent = denoise(runtime.transformer, embedding, noise, check=check)
        finally:
            runtime.close()
            del runtime
            gc.collect()
            torch.cuda.empty_cache()
        check()
        vae = AutoencoderKLMiniMaxH3Image.from_pretrained(source["model_dir"], subfolder="vae_diffusers",
                local_files_only=True, torch_dtype=torch.float32, low_cpu_mem_usage=True).to(device).requires_grad_(False).eval()
        image = decode_image(vae, latent, check=check, output_height=specification.height,
                             output_width=specification.width, output_type="pil")[0]
        image.save(request["output"], format="WEBP", lossless=True)
    return {"output": request["output"], "nsfw_level": "nsfw"}


def main():
    with redirect_stdout(sys.stderr):
        result = sample(json.load(sys.stdin), check_only="--check" in sys.argv[1:])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
