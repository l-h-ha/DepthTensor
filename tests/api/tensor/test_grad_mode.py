import pytest

import depthtensor as dt

def test_no_grad_restores_after_nested_calls():
    @dt.no_grad()
    def paused():
        return dt.is_grad_enabled()

    assert dt.is_grad_enabled()
    with pytest.raises(RuntimeError, match="stop"):
        with dt.no_grad():
            assert not paused()
            assert not dt.is_grad_enabled()
            raise RuntimeError("stop")

    assert dt.is_grad_enabled()
    assert not paused()
    assert dt.is_grad_enabled()

@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda x: dt.add(x, 1.0, requires_grad=True), id="add"),
        pytest.param(dt.square, id="square"),
        pytest.param(lambda x: x @ x, id="matmul"),
        pytest.param(dt.sum, id="sum"),
        pytest.param(dt.mean, id="mean"),
        pytest.param(dt.max, id="max"),
        pytest.param(lambda x: x[:, 1], id="slice"),
        pytest.param(lambda x: x.copy(copy_prev=True, copy_requires_grad=True), id="copy"),
        pytest.param(lambda x: x.transpose(), id="transpose"),
        pytest.param(lambda x: x.transpose().contiguous(), id="contiguous"),
        pytest.param(lambda x: x.to_device(x.device, clear_prev=False), id="to_device"),
        pytest.param(lambda x: x.clip(-1.0, 1.0), id="clip"),
        pytest.param(lambda x: dt.where(x > 0, x, -x), id="where"),
        pytest.param(dt.relu, id="relu"),
    ],
)
def test_no_grad_skips_operation_history(device, assert_allclose, operation):
    x = dt.Tensor([[-2.0, 1.0], [3.0, -4.0]], device=device, requires_grad=True)
    y = x + 1.0
    expected = operation(y)
    assert expected.requires_grad and expected.prev and expected.grad_fn is not None

    with dt.no_grad():
        result = operation(y)

    assert not result.requires_grad
    assert result.prev == () and result.grad_fn is None
    assert result.device == device
    assert_allclose(result, expected)
    assert y.requires_grad and y.prev == (x,)

def test_no_grad_keeps_explicit_leaves_trainable(device, assert_allclose):
    with dt.no_grad():
        x = dt.Tensor([2.0, 3.0], device=device, requires_grad=True)
        w = dt.ones((2,), device=device, requires_grad=True)
        b = dt.randn(2, device=device, requires_grad=True)
        detached = x*x

    for leaf in (x, w, b):
        assert leaf.requires_grad
        assert leaf.prev == () and leaf.grad_fn is None

    (x*w + b + detached).sum().backward()
    assert_allclose(x.grad, [1.0, 1.0])
    assert_allclose(w.grad, [2.0, 3.0])
    assert_allclose(b.grad, [1.0, 1.0])
