import llaisys
import torch

from test_utils import check_equal


def make_i64_tensor(torch_tensor: torch.Tensor) -> llaisys.Tensor:
    tensor = llaisys.Tensor(torch_tensor.shape, dtype=llaisys.DataType.I64)
    tensor.load(torch_tensor.data_ptr())
    return tensor


def test_singleton_dimension_contiguity():
    torch_tensor = torch.arange(6, dtype=torch.int64).reshape(2, 3, 1)
    tensor = make_i64_tensor(torch_tensor)

    torch_result = torch_tensor.permute(0, 2, 1)
    result = tensor.permute(0, 2, 1)

    assert result.shape() == torch_result.shape
    assert result.strides() == torch_result.stride()
    assert result.is_contiguous() == torch_result.is_contiguous()
    assert check_equal(result, torch_result, strict=True)


def test_empty_and_scalar_metadata():
    empty = llaisys.Tensor((2, 0, 3), dtype=llaisys.DataType.I64)
    assert empty.is_contiguous()

    empty_view = empty.view(0, 6)
    assert empty_view.shape() == (0, 6)
    assert empty_view.strides() == (6, 1)
    assert empty_view.is_contiguous()

    scalar = llaisys.Tensor((), dtype=llaisys.DataType.I64)
    assert scalar.shape() == ()
    assert scalar.is_contiguous()

    scalar_view = scalar.view(1, 1)
    assert scalar_view.shape() == (1, 1)
    assert scalar_view.strides() == (1, 1)
    assert scalar_view.is_contiguous()


def test_slice_offset_and_contiguity():
    torch_tensor = torch.arange(60, dtype=torch.int64).reshape(3, 4, 5)
    tensor = make_i64_tensor(torch_tensor)

    inner = tensor.slice(2, 1, 4)
    torch_inner = torch_tensor[:, :, 1:4]
    assert inner.data_ptr() - tensor.data_ptr() == torch_tensor.element_size()
    assert not inner.is_contiguous()
    assert check_equal(inner, torch_inner, strict=True)

    outer = tensor.slice(0, 1, 3)
    torch_outer = torch_tensor[1:3]
    assert outer.is_contiguous()
    assert check_equal(outer, torch_outer, strict=True)


def test_compatible_non_contiguous_view():
    torch_base = torch.arange(60, dtype=torch.int64).reshape(2, 3, 10)
    base = make_i64_tensor(torch_base)

    torch_gap = torch_base[:, :, :5]
    gap = base.slice(2, 0, 5)
    torch_result = torch_gap.view(6, 5)
    result = gap.view(6, 5)

    assert result.shape() == torch_result.shape
    assert result.strides() == torch_result.stride()
    assert result.data_ptr() == gap.data_ptr()
    assert not result.is_contiguous()
    assert check_equal(result, torch_result, strict=True)


def test_contiguous_fast_and_copy_paths():
    torch_tensor = torch.arange(24, dtype=torch.int64).reshape(2, 3, 4)
    tensor = make_i64_tensor(torch_tensor)

    fast = tensor.contiguous()
    assert fast.data_ptr() == tensor.data_ptr()
    assert fast.is_contiguous()

    torch_permuted = torch_tensor.permute(2, 0, 1)
    permuted = tensor.permute(2, 0, 1)
    copied = permuted.contiguous()

    assert copied.data_ptr() != permuted.data_ptr()
    assert copied.is_contiguous()
    assert check_equal(copied, torch_permuted.contiguous(), strict=True)


def test_reshape_zero_copy_and_copy_paths():
    torch_tensor = torch.arange(24, dtype=torch.int64).reshape(2, 3, 4)
    tensor = make_i64_tensor(torch_tensor)

    zero_copy = tensor.reshape(4, 6)
    assert zero_copy.data_ptr() == tensor.data_ptr()
    assert check_equal(zero_copy, torch_tensor.reshape(4, 6), strict=True)

    torch_permuted = torch_tensor.permute(1, 0, 2)
    permuted = tensor.permute(1, 0, 2)
    copied = permuted.reshape(6, 4)

    assert copied.data_ptr() != permuted.data_ptr()
    assert copied.is_contiguous()
    assert check_equal(copied, torch_permuted.reshape(6, 4), strict=True)


def test_to_cpu_h2h():
    torch_tensor = torch.arange(24, dtype=torch.int64).reshape(2, 3, 4)
    tensor = make_i64_tensor(torch_tensor)

    result = tensor.to(llaisys.DeviceType.CPU)

    assert result.device_type() == llaisys.DeviceType.CPU
    assert result.device_id() == 0
    assert result.data_ptr() != tensor.data_ptr()
    assert result.is_contiguous()
    assert check_equal(result, torch_tensor, strict=True)


if __name__ == "__main__":
    test_singleton_dimension_contiguity()
    test_empty_and_scalar_metadata()
    test_slice_offset_and_contiguity()
    test_compatible_non_contiguous_view()
    test_contiguous_fast_and_copy_paths()
    test_reshape_zero_copy_and_copy_paths()
    test_to_cpu_h2h()
    print("Extended tensor tests passed")
