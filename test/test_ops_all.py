#!/usr/bin/env python3
"""一次性运行全部 8 个算子测试,同时输出每个用例的结果与耗时。

用法:
    python test/test_ops_all.py [--device cpu|nvidia|metax] [--profile]

- 每个用例都会执行正确性校验(PASS/FAIL)并统计单次耗时。
- 加 --profile 时,每个用例还会额外运行 Torch vs LLAISYS 的 benchmark
  (warmup=10, repeat=100),与 test/ops/*.py 的 --profile 行为一致。
- 任一用例失败时进程以非零码退出,便于接入 CI。

测试用例配置与 test/ops/{add,argmax,embedding,linear,rms_norm,rope,
self_attention,swiglu}.py 各自 main 中的配置保持一致。
"""

import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from test.ops import (  # noqa: E402
    add as _add,
    argmax as _argmax,
    embedding as _embedding,
    linear as _linear,
    rms_norm as _rms_norm,
    rope as _rope,
    self_attention as _self_attention,
    swiglu as _swiglu,
)


def build_cases(device, profile):
    """返回 [(op_name, [(desc, fn), ...]), ...],fn 无参、跑单个用例。

    每个 op 的用例与其独立测试文件 main 中的配置一一对应。
    """
    f32 = ("f32", 1e-5, 1e-5)
    f16 = ("f16", 1e-3, 1e-3)
    bf16 = ("bf16", 1e-2, 1e-2)
    ops = []

    # --- add ---
    cases = []
    for shape in [(2, 3), (512, 4096)]:
        for dtype, atol, rtol in [f32, f16, ("bf16", 1e-3, 1e-3)]:
            cases.append(
                (
                    f"shape={shape} <{dtype}>",
                    lambda shape=shape, dtype=dtype, atol=atol, rtol=rtol: _add.test_op_add(
                        shape, dtype, atol, rtol, device, profile
                    ),
                )
            )
    ops.append(("add", cases))

    # --- argmax ---
    cases = []
    for shape in [(4,), (4096,)]:
        for dtype in ["f32", "f16", "bf16"]:
            cases.append(
                (
                    f"shape={shape} <{dtype}>",
                    lambda shape=shape, dtype=dtype: _argmax.test_op_argmax(
                        shape, dtype, device, profile
                    ),
                )
            )
    ops.append(("argmax", cases))

    # --- embedding ---
    # 注意:test/ops/embedding.py 中 check_equal 未加 assert,结果不符时
    # 该用例不会抛异常,只会打印;此处沿用其行为以保证与单独运行一致。
    cases = []
    for idx_shape, embd_shape in [((1,), (2, 3)), ((50,), (512, 4096))]:
        for dtype in ["f32", "f16", "bf16"]:
            cases.append(
                (
                    f"idx={idx_shape} embd={embd_shape} <{dtype}>",
                    lambda idx_shape=idx_shape, embd_shape=embd_shape, dtype=dtype: _embedding.test_op_embedding(
                        idx_shape, embd_shape, dtype, device, profile
                    ),
                )
            )
    ops.append(("embedding", cases))

    # --- linear ---
    cases = []
    for out_shape, x_shape, w_shape, use_bias in [
        ((2, 3), (2, 4), (3, 4), True),
        ((512, 4096), (512, 4096), (4096, 4096), True),
    ]:
        for dtype, atol, rtol in [f32, f16, bf16]:
            cases.append(
                (
                    f"out={out_shape} x={x_shape} w={w_shape} <{dtype}>",
                    lambda out_shape=out_shape, x_shape=x_shape, w_shape=w_shape,
                    use_bias=use_bias, dtype=dtype, atol=atol, rtol=rtol: _linear.test_op_linear(
                        out_shape, x_shape, w_shape, use_bias, dtype, atol, rtol, device, profile
                    ),
                )
            )
    ops.append(("linear", cases))

    # --- rms_norm ---
    cases = []
    for shape in [(1, 4), (512, 4096)]:
        for dtype, atol, rtol in [f32, f16, bf16]:
            cases.append(
                (
                    f"shape={shape} <{dtype}>",
                    lambda shape=shape, dtype=dtype, atol=atol, rtol=rtol: _rms_norm.test_op_rms_norm(
                        shape, dtype, atol, rtol, device, profile
                    ),
                )
            )
    ops.append(("rms_norm", cases))

    # --- rope ---
    cases = []
    for shape, start_end in [((2, 1, 4), (0, 2)), ((512, 4, 4096), (512, 1024))]:
        for dtype, atol, rtol in [("f32", 1e-4, 1e-4), f16, bf16]:
            cases.append(
                (
                    f"shape={shape} pos={start_end} <{dtype}>",
                    lambda shape=shape, start_end=start_end, dtype=dtype,
                    atol=atol, rtol=rtol: _rope.test_op_rope(
                        shape, start_end, dtype, atol, rtol, device, profile
                    ),
                )
            )
    ops.append(("rope", cases))

    # --- self_attention ---
    cases = []
    for qlen, kvlen, nh, nkvh, hd in [(2, 2, 1, 1, 4), (5, 11, 4, 2, 8)]:
        for dtype, atol, rtol in [f32, f16, bf16]:
            cases.append(
                (
                    f"qlen={qlen} kvlen={kvlen} nh={nh} nkvh={nkvh} hd={hd} <{dtype}>",
                    lambda qlen=qlen, kvlen=kvlen, nh=nh, nkvh=nkvh, hd=hd,
                    dtype=dtype, atol=atol, rtol=rtol: _self_attention.test_op_self_attention(
                        qlen, kvlen, nh, nkvh, hd, dtype, atol, rtol, device, profile
                    ),
                )
            )
    ops.append(("self_attention", cases))

    # --- swiglu ---
    cases = []
    for shape in [(2, 3), (512, 4096)]:
        for dtype, atol, rtol in [f32, f16, bf16]:
            cases.append(
                (
                    f"shape={shape} <{dtype}>",
                    lambda shape=shape, dtype=dtype, atol=atol, rtol=rtol: _swiglu.test_op_swiglu(
                        shape, dtype, atol, rtol, device, profile
                    ),
                )
            )
    ops.append(("swiglu", cases))

    return ops


def fmt_time(ms):
    if ms >= 1000:
        return f"{ms / 1000:.2f} s"
    return f"{ms:.2f} ms"


def main():
    parser = argparse.ArgumentParser(
        description="一次性测试全部算子:结果正确性 + 耗时",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "nvidia", "metax"], type=str
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="对每个用例额外运行 Torch vs LLAISYS benchmark(warmup=10, repeat=100)",
    )
    args = parser.parse_args()

    ops = build_cases(args.device, args.profile)
    total_cases = sum(len(cases) for _, cases in ops)

    print("=" * 78)
    print(f" LLAISYS 全算子测试  device={args.device}  profile={args.profile}")
    print(f" 算子数: {len(ops)}  用例数: {total_cases}")
    print("=" * 78)

    summary = []
    total_start = time.perf_counter()
    for i, (op_name, cases) in enumerate(ops, 1):
        print(f"\n[{i}/{len(ops)}] Ops.{op_name}  ({len(cases)} cases)")
        passed = 0
        for desc, fn in cases:
            start = time.perf_counter()
            try:
                fn()
                ok = True
                status = "PASS"
            except Exception as e:  # noqa: BLE001
                ok = False
                status = f"FAIL: {type(e).__name__}: {e}"
            elapsed = (time.perf_counter() - start) * 1000
            passed += ok
            mark = "\033[92m" if ok else "\033[91m"
            print(f"   {desc:<46} {mark}{status:<8}\033[0m {fmt_time(elapsed)}")
        summary.append((op_name, len(cases), passed, len(cases) - passed))

    total_time = (time.perf_counter() - total_start) * 1000

    print("\n" + "=" * 78)
    print(" 汇总")
    print("=" * 78)
    print(f"{'算子':<16}{'用例':>6}{'通过':>6}{'失败':>6}")
    tot = passed_all = failed_all = 0
    for op_name, total, passed, failed in summary:
        tot += total
        passed_all += passed
        failed_all += failed
        print(f"{op_name:<16}{total:>6}{passed:>6}{failed:>6}")
    print("-" * 78)
    print(f"{'合计':<16}{tot:>6}{passed_all:>6}{failed_all:>6}")
    print(f"\n总耗时: {fmt_time(total_time)}")

    if failed_all:
        print("\033[91m存在失败的用例,请检查上方输出!\033[0m")
        sys.exit(1)
    print("\033[92mAll ops passed!\033[0m")


if __name__ == "__main__":
    main()
