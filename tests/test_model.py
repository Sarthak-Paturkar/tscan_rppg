"""Unit tests for the TS-CAN model and loss. Runs without pytest:

    python tests/test_model.py

Optional: compare with the rPPG-Toolbox code itself. Download its neural_methods/model/TS_CAN.py and point
RPPG_TOOLBOX_TSCAN at it; the test then copies our weights into the toolbox model and checks that both
give the same output. Without that variable the comparison is skipped.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from rppg.losses import masked_mse  # noqa: E402
from rppg.models import TSCAN, TSM, AttentionMask, build_model, count_parameters, dense_input_size  # noqa: E402
from rppg.utils.config import load_config  # noqa: E402

torch.manual_seed(0)
EXPECTED_PARAMS_36 = 532_899   # 2 x 65,568 (branches) + 33 + 65 (masks) + 401,536 + 129 (dense)


class SkipTest(Exception):
    pass


def test_tsm_shift_pattern():
    # 1 group of 4 frames, 6 channels; value = 10 * frame + channel
    x = (torch.arange(4).view(4, 1, 1, 1) * 10 + torch.arange(6).view(1, 6, 1, 1)).float()
    y = TSM(n_segment=4)(x)[:, :, 0, 0]
    # channels 0-1 (first third) come from the next frame, last frame gets zeros
    assert y[:3, 0].tolist() == [10, 20, 30] and y[3, 0] == 0
    # channels 2-3 come from the previous frame, first frame gets zeros
    assert y[1:, 2].tolist() == [2, 12, 22] and y[0, 2] == 0
    # channels 4-5 unchanged
    assert torch.equal(y[:, 4:], x[:, 4:, 0, 0])


def test_tsm_groups_do_not_mix():
    x = torch.randn(20, 6, 2, 2)
    x2 = x.clone()
    x2[10:] += 5.0                                   # change only the second group of 10
    t = TSM(n_segment=10)
    assert torch.equal(t(x)[:10], t(x2)[:10])


def test_attention_mask_mean_is_half():
    g = torch.sigmoid(torch.randn(8, 1, 34, 34))
    m = AttentionMask()(g)
    assert torch.allclose(m.mean(dim=(1, 2, 3)), torch.full((8,), 0.5), atol=1e-6)


def test_dense_input_sizes_match_toolbox_table():
    assert {s: dense_input_size(s) for s in (36, 72, 96, 128)} == {36: 3136, 72: 16384, 96: 30976, 128: 57600}


def test_parameter_count():
    assert count_parameters(TSCAN(frame_depth=10, img_size=36)) == EXPECTED_PARAMS_36


def test_layer_shapes():
    model = TSCAN(frame_depth=10, img_size=36).eval()
    seen = {}
    for name in ("motion_conv2", "avg_pooling_1", "motion_conv4", "avg_pooling_3", "final_dense_1"):
        getattr(model, name).register_forward_hook(lambda m, i, o, n=name: seen.__setitem__(n, tuple(o.shape)))
    x = torch.randn(2 * 180, 6, 36, 36)
    out, (g1, g2) = model(x, return_masks=True)
    N = 360
    assert seen == {"motion_conv2": (N, 32, 34, 34), "avg_pooling_1": (N, 32, 17, 17),
                    "motion_conv4": (N, 64, 15, 15), "avg_pooling_3": (N, 64, 7, 7),
                    "final_dense_1": (N, 128)}, seen
    assert tuple(g1.shape) == (N, 1, 34, 34) and tuple(g2.shape) == (N, 1, 15, 15)
    assert tuple(out.shape) == (N, 1)


def test_windows_are_independent_in_eval_mode():
    """Changing window 2 must not change the prediction for window 1 (TSM groups stay inside a window)."""
    model = TSCAN(frame_depth=10, img_size=36).eval()
    x = torch.randn(360, 6, 36, 36)
    x2 = x.clone()
    x2[180:] = torch.randn(180, 6, 36, 36)
    with torch.no_grad():
        assert torch.allclose(model(x)[:180], model(x2)[:180])


def test_rejects_frame_count_not_multiple_of_depth():
    try:
        TSCAN(frame_depth=10)(torch.randn(25, 6, 36, 36))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_build_from_config_and_backward():
    cfg = load_config("tscan_ubfc_cv5.json")
    model = build_model(cfg)
    assert count_parameters(model) == EXPECTED_PARAMS_36
    x, y = torch.randn(180, 6, 36, 36), torch.randn(180)
    mask = torch.ones(180, dtype=torch.bool)
    loss = masked_mse(model(x), y, mask)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_masked_mse_ignores_masked_samples():
    p, t = torch.zeros(4), torch.tensor([1.0, 1.0, 1.0, 100.0])
    m = torch.tensor([True, True, True, False])
    assert masked_mse(p, t, m).item() == 1.0
    assert masked_mse(p, t).item() > 1.0


def test_same_output_as_toolbox_code():
    path = os.environ.get("RPPG_TOOLBOX_TSCAN")
    if not path:
        raise SkipTest("set RPPG_TOOLBOX_TSCAN to the toolbox's TS_CAN.py to run this comparison")
    spec = importlib.util.spec_from_file_location("toolbox_ts_can", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ours = TSCAN(frame_depth=10, img_size=36).eval()
    ref = mod.TSCAN(frame_depth=10, img_size=36).eval()
    missing = ref.load_state_dict(ours.state_dict(), strict=True)       # same names, same shapes
    assert not missing.missing_keys and not missing.unexpected_keys
    x = torch.randn(360, 6, 36, 36)
    with torch.no_grad():
        a, b = ours(x), ref(x)
    assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except SkipTest as e:
            skipped += 1
            print(f"SKIP  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e!r}")
    print(f"\n{len(tests) - failed - skipped}/{len(tests)} passed, {skipped} skipped")
    sys.exit(1 if failed else 0)
