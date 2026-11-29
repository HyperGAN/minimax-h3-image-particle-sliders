from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from minimax_h3_image_sliders import merge as api


def test_original_fp4_identity_and_target_order():
    source = dict(api.IDENTITY, native_sources={"native_adapter.py": api.IDENTITY["native_adapter_sha256"]})
    api._identity(source)
    for key in ("repository", "revision", "precision_profile", "native_sources"):
        changed = dict(source)
        changed.pop(key)
        with pytest.raises(ValueError, match="identity"):
            api._identity(changed)
    assert len(set(api.TARGETS)) == 208
    assert api.TARGETS[0] == "token_refiner.refiner_blocks.0.attn.to_q"
    assert api.TARGETS[8] == "transformer_blocks.0.attn.to_q"
    assert api.TARGETS[-1] == "transformer_blocks.49.attn.to_out.0"


def test_denoise_owner_restores_original_scale(monkeypatch):
    core = pytest.importorskip("particle_slider_merging.routed_union")
    trace = []
    @contextmanager
    def scaled(value):
        trace.append(value)
        try:
            yield
        finally:
            trace.append("restored")
    @contextmanager
    def attach(host, path, **kw):
        assert host is model and kw["targets"] == api.TARGETS and kw["model"] == api.MODEL
        yield "union"

    model = object()
    runtime = SimpleNamespace(transformer=model, adapter=SimpleNamespace(scaled=scaled, names=api.TARGETS),
                              model_identity=dict(api.IDENTITY, native_sources={"native_adapter.py": api.IDENTITY["native_adapter_sha256"]}))
    monkeypatch.setattr(core, "attach", attach)
    with pytest.raises(RuntimeError):
        with api.attached_merge(runtime, "merged.safetensors") as union:
            assert union == "union" and trace == [0.]
            raise RuntimeError("cancel sample")
    assert trace == [0., "restored"]
