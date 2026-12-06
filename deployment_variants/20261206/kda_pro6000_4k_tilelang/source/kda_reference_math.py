import triton
import triton.language as tl

@triton.jit
def _native_dot(x, y, ROWS: tl.constexpr):
    # The batch-one SGLang kernel assigns four consecutive K elements to a
    # lane. Preserve its FP32 FMA order and warp reduction across those lanes.
    xe, xo = tl.split(tl.reshape(x, (ROWS, 64, 2)))
    ye, yo = tl.split(tl.reshape(y, (ROWS, 64, 2)))
    x0, x2 = tl.split(tl.reshape(xe, (ROWS, 32, 2)))
    x1, x3 = tl.split(tl.reshape(xo, (ROWS, 32, 2)))
    y0, y2 = tl.split(tl.reshape(ye, (ROWS, 32, 2)))
    y1, y3 = tl.split(tl.reshape(yo, (ROWS, 32, 2)))
    acc = tl.fma(x0, y0, x1 * y1)
    acc = tl.fma(x2, y2, acc)
    acc = tl.fma(x3, y3, acc)
    lane = tl.arange(0, 32)
    for i in tl.static_range(5):
        peer = tl.broadcast_to((lane ^ (16 >> i))[None, :], (ROWS, 32))
        acc += tl.gather(acc, peer, 1)
    return tl.sum(tl.where(lane[None, :] == 0, acc, 0.), 1)
