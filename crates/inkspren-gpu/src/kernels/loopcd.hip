#include "decode_common.h"

struct HiddenArgs { uint offsets[2], reference, stride; float alpha; };
static_assert(sizeof(HiddenArgs) == 20);

INK_KERNEL(k_loopcd_reference) {
    const auto args = arg<HiddenArgs>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint tap = blockIdx.y;
    const uint row = blockIdx.z * args.stride;
    if (i < E) A[row + args.reference + tap * E + i] = A[row + args.offsets[tap] + i];
}

INK_KERNEL(k_loopcd_hidden) {
    const auto args = arg<HiddenArgs>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint tap = blockIdx.y;
    const uint row = blockIdx.z * args.stride;
    if (i < E) {
        const uint dest = row + args.offsets[tap] + i;
        const float strong = A[dest];
        const float weak = A[row + args.reference + tap * E + i];
        A[dest] = strong + args.alpha * (strong - weak);
    }
}

struct SteerL17Args {
    uint cur_off, stride, rows, tok_base;
    uint end_msg_id, text_id, dir_lo, dir_hi;
};
static_assert(sizeof(SteerL17Args) == 32);

// Thinking-only L17->Coda residual steering (dir[0..E] = direction, dir[E] = live scale).
// Arena rows are stored in reverse chronological order: row_idx 0 is chronological token (rows - 1).
INK_KERNEL(k_steer_l17_coda) {
    const auto args = arg<SteerL17Args>(packed_args);
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const float *dir = reinterpret_cast<const float *>(ulong(args.dir_hi) << 32 | args.dir_lo);
    const float sc = dir[E];
    if (sc == 0.0f) return;
    const uint row_idx = blockIdx.y;
    const uint ti = (args.rows - 1u) - row_idx;
    if (args.end_msg_id != 0u || args.text_id != 0u) {
        for (uint j = 0u; j <= ti; ++j) {
            const uint tk = (uint) toks[args.tok_base + j];
            if ((args.end_msg_id != 0u && tk == args.end_msg_id) ||
                (args.text_id != 0u && tk == args.text_id)) return;
        }
    }
    A[row_idx * args.stride + args.cur_off + i] += sc * dir[i];
}
