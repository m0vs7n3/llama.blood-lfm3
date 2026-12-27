// Checks src/cuda_bridge.c on a real GPU, without Blood. From the repo root, after tools/build_cuda.sh:
//   clang -std=gnu23 -Wall -Wextra -Werror -Isrc tests/cuda_bridge_test.c src/cuda_bridge.c -ldl -o cuda_bridge_test
//   ./cuda_bridge_test
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "metal_bridge.h"

static const char *err(void) {
    static char buf[2048];
    buf[bc_last_error((uint8_t *)buf, sizeof buf - 1)] = 0;
    return buf;
}
#define OK(call) do { if ((call) != 0) { printf("FAIL line %d: %s\n", __LINE__, err()); exit(1); } } while (0)
#define REFUSES(call, text) do {                                                                    \
    if ((call) == 0) { printf("FAIL line %d: accepted, want an error with \"%s\"\n", __LINE__, text); exit(1); } \
    if (!strstr(err(), text)) { printf("FAIL line %d: \"%s\" lacks \"%s\"\n", __LINE__, err(), text); exit(1); } \
} while (0)
#define CHECK(cond) do { if (!(cond)) { printf("FAIL line %d: %s\n", __LINE__, #cond); exit(1); } } while (0)

static uint64_t dev, queue;

static void buffers(void) {
    uint64_t a, b;
    uint8_t in[64], out[64];
    for (int i = 0; i < 64; i++) in[i] = (uint8_t)i;
    OK(bc_buffer_new(dev, 64, &a));
    OK(bc_buffer_new(dev, 64, &b));
    CHECK(bc_device_info(dev, 2) == 128);
    OK(bc_buffer_read(b, 0, out, 64));
    for (int i = 0; i < 64; i++) CHECK(out[i] == 0); // a new buffer holds zeros
    OK(bc_buffer_write(a, 0, in, 64));
    REFUSES(bc_buffer_write(a, 1, in, 64), "out of range");
    REFUSES(bc_buffer_read(a, 65, out, 0), "out of range");
    OK(bc_buffer_copy(b, 8, a, 16, 32));
    OK(bc_buffer_read(b, 0, out, 64));
    CHECK(out[7] == 0 && out[8] == 16 && out[39] == 47 && out[40] == 0);
    REFUSES(bc_buffer_copy(b, 40, a, 0, 32), "destination");
    REFUSES(bc_buffer_copy(b, 0, a, 48, 32), "source");
    REFUSES(bc_buffer_copy(b, 1, a, 0, UINT64_MAX), "destination");
    REFUSES(bc_buffer_copy(b, 0, 0, 0, 1), "without a buffer");
    OK(bc_buffer_copy(a, 4, a, 0, 32)); // overlapping, up then down
    OK(bc_buffer_read(a, 0, out, 64));
    for (int i = 0; i < 32; i++) CHECK(out[4 + i] == i);
    OK(bc_buffer_copy(a, 0, a, 4, 32));
    OK(bc_buffer_read(a, 0, out, 64));
    for (int i = 0; i < 32; i++) CHECK(out[i] == i);
    bc_release(a);
    bc_release(b);
    CHECK(bc_device_info(dev, 2) == 0);
    puts("ok   buffers");
}

// A file longer than one 64 MB upload piece, with an odd size.
static void map_file(void) {
    char path[] = "/tmp/bridge_XXXXXX";
    const size_t len = ((size_t)64 << 20) + 12345;
    uint8_t *data = malloc(len), back[4096];
    for (size_t i = 0; i < len; i++) data[i] = (uint8_t)(i * 2654435761u >> 13);
    int fd = mkstemp(path);
    CHECK(fd >= 0 && write(fd, data, len) == (ssize_t)len);
    close(fd);
    uint64_t f, b, n = 0;
    OK(bc_map_file(dev, (const uint8_t *)path, strlen(path), &f, &n));
    unlink(path);
    CHECK(n == len);
    OK(bc_buffer_read(f, len - 100, back, 100)); // from the host mapping
    CHECK(memcmp(back, data + len - 100, 100) == 0);
    OK(bc_buffer_new(dev, sizeof back, &b));
    const size_t at[] = {0, ((size_t)64 << 20) - 2048, len - sizeof back};
    for (int i = 0; i < 3; i++) { // from GPU memory
        OK(bc_buffer_copy(b, 0, f, at[i], sizeof back));
        OK(bc_buffer_read(b, 0, back, sizeof back));
        CHECK(memcmp(back, data + at[i], sizeof back) == 0);
    }
    REFUSES(bc_buffer_write(f, 0, back, 1), "read-only");
    REFUSES(bc_buffer_copy(f, 0, b, 0, 1), "read-only");
    REFUSES(bc_map_file(dev, (const uint8_t *)"/no/file", 8, &f, &n), "No such file");
    bc_release(f);
    bc_release(b);
    CHECK(bc_device_info(dev, 2) == 0);
    free(data);
    puts("ok   map_file");
}

static void dispatch(void) {
    uint64_t lib, pipe, cb, enc, w, x, y, t0 = 0, t1 = 0, prev = 0;
    const char *name = "mul_mm_pre_q4_0";
    const uint32_t consts[5] = {1, 24, 8, 128, 512}, params[4] = {32, 1, 1, 18};
    uint8_t block[18] = {0x00, 0x3C}; // scale 1.0, every code 9, so every weight is 1
    memset(block + 2, 0x99, 16);
    float in[32], out;
    for (int i = 0; i < 32; i++) in[i] = (float)i;
    OK(bc_library_new(dev, &lib));
    REFUSES(bc_pipeline_new(dev, lib, (const uint8_t *)"nope", 4, consts, 5, &pipe), "no CUDA kernel nope");
    OK(bc_pipeline_new(dev, lib, (const uint8_t *)name, strlen(name), consts, 5, &pipe));
    CHECK(bc_pipeline_info(pipe, 0) >= 256 && bc_pipeline_info(pipe, 1) == 32 && bc_pipeline_info(pipe, 2) == 16384);
    OK(bc_buffer_new(dev, 18, &w));
    OK(bc_buffer_new(dev, sizeof in, &x));
    OK(bc_buffer_new(dev, 4, &y));
    OK(bc_buffer_write(w, 0, block, 18));
    OK(bc_buffer_write(x, 0, (const uint8_t *)in, sizeof in));
    for (int i = 0; i < 2; i++) {
        OK(bc_cb_begin(queue, &cb, &enc));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "without a pipeline");
        OK(bc_enc_pipeline(enc, pipe));
        OK(bc_enc_buffer(enc, 0, w, 0));
        REFUSES(bc_enc_buffer(enc, 1, x, sizeof in), "bad buffer binding");
        OK(bc_enc_u32s(enc, 3, params, 4));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "argument 1 has 0 bytes bound, want 8");
        OK(bc_enc_buffer(enc, 1, x, 0));
        OK(bc_enc_buffer(enc, 2, y, 0));
        OK(bc_enc_u32s(enc, 3, params, 3));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "argument 3 has 12 bytes bound, want 16");
        OK(bc_enc_u32s(enc, 3, params, 4));
        OK(bc_enc_u32s(enc, 2, params, 2));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "kind mismatch");
        OK(bc_enc_buffer(enc, 2, y, 0));
        REFUSES(bc_enc_dispatch(enc, 0, 1, 1, 256, 1, 1), "empty dispatch");
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 2048, 1, 1), "too many threads");
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 128, 1, 1), "bad block size");
        OK(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1));
        OK(bc_enc_barrier(enc));
        OK(bc_enc_buffer(enc, 4, y, 0));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "argument 4 has 8 bytes bound, want 0");
        OK(bc_enc_pipeline(enc, pipe));
        REFUSES(bc_enc_u32s(enc, 0, params, 0), "bad params binding");
        OK(bc_cb_commit(cb, enc));
        OK(bc_cb_wait(cb, &t0, &t1));
        CHECK(t1 > t0 && t0 >= prev && t1 - t0 < 1000000000u);
        prev = t0;
        OK(bc_buffer_read(y, 0, (uint8_t *)&out, 4));
        CHECK(out == 496.0f); // 0 + 1 + ... + 31
    }
    bc_release(w); bc_release(x); bc_release(y);
    bc_release(pipe);
    bc_release(lib);
    printf("ok   dispatch (GPU time of one kernel: %llu ns)\n", (unsigned long long)(t1 - t0));
}

int main(void) {
    OK(bc_device_open(&dev, &queue));
    buffers();
    map_file();
    dispatch();
    bc_release(queue);
    bc_release(dev);
    puts("cuda_bridge_test: PASS");
    return 0;
}
