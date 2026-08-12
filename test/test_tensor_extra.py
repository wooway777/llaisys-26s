import llaisys
import torch

from test_utils import check_equal, llaisys_device, llaisys_dtype


def make_llaisys_tensor(torch_tensor: torch.Tensor) -> llaisys.Tensor:
    tensor = llaisys.Tensor(
        torch_tensor.shape,
        dtype=llaisys_dtype("i64"),
        device=llaisys_device("cpu"),
    )
    tensor.load(torch_tensor.data_ptr())
    return tensor


def test_non_contiguous_metadata_views():
    torch_base = torch.arange(48, dtype=torch.int64).reshape(2, 3, 8)
    llaisys_base = make_llaisys_tensor(torch_base)

    torch_slice = torch_base[:, :, 1:7]
    llaisys_slice = llaisys_base.slice(2, 1, 7)
    assert not llaisys_slice.is_contiguous()
    assert check_equal(llaisys_slice, torch_slice, strict=True)

    torch_permuted = torch_slice.permute(1, 0, 2)
    llaisys_permuted = llaisys_slice.permute(1, 0, 2)
    assert llaisys_permuted.strides() == torch_permuted.stride()
    assert check_equal(llaisys_permuted, torch_permuted, strict=True)

    # Splitting the final contiguous chunk is legal even though the full
    # tensor is non-contiguous.
    torch_view = torch_permuted.view(3, 2, 2, 3)
    llaisys_view = llaisys_permuted.view(3, 2, 2, 3)
    assert llaisys_view.strides() == torch_view.stride()
    assert check_equal(llaisys_view, torch_view, strict=True)


def test_singleton_and_empty_contiguity():
    torch_singleton = torch.arange(6, dtype=torch.int64).reshape(2, 1, 3)
    llaisys_singleton = make_llaisys_tensor(torch_singleton)

    torch_permuted = torch_singleton.permute(1, 0, 2)
    llaisys_permuted = llaisys_singleton.permute(1, 0, 2)
    assert torch_permuted.is_contiguous()
    assert llaisys_permuted.is_contiguous()
    assert llaisys_permuted.strides() == torch_permuted.stride()

    torch_empty = torch.empty((2, 0, 3), dtype=torch.int64)
    llaisys_empty = llaisys.Tensor(
        torch_empty.shape,
        dtype=llaisys_dtype("i64"),
        device=llaisys_device("cpu"),
    )
    assert llaisys_empty.is_contiguous()
    assert llaisys_empty.strides() == torch_empty.stride()

    torch_empty_view = torch_empty.view(0, 6)
    llaisys_empty_view = llaisys_empty.view(0, 6)
    assert llaisys_empty_view.strides() == torch_empty_view.stride()


if __name__ == "__main__":
    test_non_contiguous_metadata_views()
    test_singleton_and_empty_contiguity()
    print("\n\033[92mExtra tensor tests passed!\033[0m\n")
