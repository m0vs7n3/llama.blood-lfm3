#pragma once
/* ABI helpers shared by the Linux/Metal bc_* bridge translation units. */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/statvfs.h>

static int32_t bc_fail(const char *msg);

static inline int32_t bc_disk_free_shared(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;
    struct statvfs v;
    if (statvfs(p, &v) != 0) return bc_fail(strerror(errno));
    *out_bytes = (uint64_t)v.f_bavail * (uint64_t)v.f_frsize;
    return 0;
}

static inline int32_t bc_enc_tgm_apply(uint32_t *shared_bytes, uint32_t index, uint64_t bytes) {
    if (bytes % 16 != 0) return bc_fail("threadgroup memory must be a multiple of 16");
    if (!shared_bytes || index != 0 || bytes > UINT32_MAX) return bc_fail("bad threadgroup memory binding");
    *shared_bytes = (uint32_t)bytes;
    return 0;
}
