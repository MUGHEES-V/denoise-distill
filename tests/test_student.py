import numpy as np
import onnxruntime
import pytest
import torch

from denoisedistill.export import export_onnx, load_student
from denoisedistill.infer import OnnxDenoiser
from denoisedistill.losses import EPS, charbonnier, distillation_loss
from denoisedistill.student import Student, count_parameters


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return Student(width=4).eval()


def test_shape_is_kept_for_sizes_that_are_multiples_of_eight(tiny):
    for h, w in [(8, 8), (16, 40), (64, 24)]:
        assert tiny(torch.rand(1, 3, h, w)).shape == (1, 3, h, w)


def test_global_residual_zero_head_returns_the_input(tiny):
    m = Student(width=4).eval()
    torch.nn.init.zeros_(m.out.weight); torch.nn.init.zeros_(m.out.bias)
    x = torch.rand(2, 3, 16, 16)
    assert torch.equal(m(x), x)


def test_default_size_is_a_few_million_parameters():
    assert 1_000_000 < count_parameters(Student()) < 10_000_000


def test_a_size_that_is_not_a_multiple_of_eight_is_not_silently_accepted(tiny):
    with pytest.raises(RuntimeError):
        tiny(torch.rand(1, 3, 20, 20))


def test_onnx_matches_pytorch_and_takes_other_sizes(tiny, tmp_path):
    path = tmp_path / "s.onnx"
    export_onnx(tiny, path, size=32)
    net = OnnxDenoiser(path, threads=1)
    for h, w in [(32, 32), (48, 16), (8, 64)]:
        x = np.random.default_rng(h).random((h, w, 3), dtype=np.float32)
        want = tiny(torch.from_numpy(x.transpose(2, 0, 1)[None]))[0].detach().numpy().transpose(1, 2, 0)
        got = net(x)
        assert got.shape == x.shape and np.abs(got - want).max() < 1e-4


def test_checkpoint_round_trip(tiny, tmp_path):
    torch.save({"student": tiny.state_dict(), "width": 4}, tmp_path / "c.pt")
    again = load_student(tmp_path / "c.pt")
    x = torch.rand(1, 3, 16, 16)
    assert torch.equal(again(x), tiny(x))


def test_charbonnier_is_smooth_at_zero_and_grows_with_error():
    a = torch.zeros(1, 3, 8, 8)
    assert abs(charbonnier(a, a).item() - EPS) < 1e-9
    assert charbonnier(a, a + 0.1) > charbonnier(a, a + 0.01)


def test_gradient_term_sees_edges_that_pixels_alone_miss():
    base = torch.zeros(1, 3, 16, 16)
    flat = base + 0.1                        # same pixel error as the striped one, but no edges
    striped = base.clone(); striped[..., ::2] += 0.2; striped[..., 1::2] += 0.0
    flat_err = base + torch.full_like(base, 0.1)
    no_grad = lambda p: distillation_loss(p, base, 0.0).item()
    with_grad = lambda p: distillation_loss(p, base, 0.1).item()
    assert abs(no_grad(flat_err) - no_grad(striped)) < 1e-3          # equal on pixels alone
    assert with_grad(striped) > with_grad(flat_err) + 1e-3             # the edges cost extra
    assert distillation_loss(flat, base, 0.1).item() >= distillation_loss(flat, base, 0.0).item()


def test_training_step_lowers_the_loss_on_a_fixed_target():
    torch.manual_seed(1)
    m, opt = Student(width=4), None
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x, target = torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16) * 0.5 + 0.25
    first = distillation_loss(m(x), target).item()
    for _ in range(30):
        opt.zero_grad(); distillation_loss(m(x), target).backward(); opt.step()
    assert distillation_loss(m(x), target).item() < first


def test_loss_is_exactly_pixels_plus_a_tenth_of_the_mean_of_the_two_gradient_terms():
    from denoisedistill.losses import GRADIENT_WEIGHT, gradients
    g = torch.Generator().manual_seed(2)
    a, b = torch.rand(2, 3, 8, 8, generator=g), torch.rand(2, 3, 8, 8, generator=g)
    (ax, ay), (bx, by) = gradients(a), gradients(b)
    want = charbonnier(a, b) + 0.1 * 0.5 * (charbonnier(ax, bx) + charbonnier(ay, by))
    assert GRADIENT_WEIGHT == 0.1
    assert abs(distillation_loss(a, b).item() - want.item()) < 1e-6


def test_gradients_are_differences_between_neighbours():
    from denoisedistill.losses import gradients
    x = torch.arange(12.0).reshape(1, 1, 3, 4)
    gx, gy = gradients(x)
    assert gx.shape == (1, 1, 3, 3) and (gx == 1).all() and gy.shape == (1, 1, 2, 4) and (gy == 4).all()


def test_skip_connections_carry_full_resolution_detail():
    torch.manual_seed(3)
    m = Student(width=4).eval()
    for up in m.up:                                    # cut the path through the bottleneck
        torch.nn.init.zeros_(up.weight); torch.nn.init.zeros_(up.bias)
    x1, x2 = torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16)
    assert not torch.allclose(m(x1) - x1, m(x2) - x2, atol=1e-5)


def test_the_head_is_subtracted_not_added():
    m = Student(width=4).eval()
    torch.nn.init.zeros_(m.out.weight); torch.nn.init.constant_(m.out.bias, 0.1)
    x = torch.rand(1, 3, 16, 16)
    assert torch.allclose(m(x), x - 0.1, atol=1e-6)
