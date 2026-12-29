// Vulkan compute bridge: the bc_* C ABI of metal_bridge.h on Linux (aarch64 tested).
// libvulkan.so.1 is opened at run time, so the build needs no Vulkan SDK at link time.
// Compute shaders come from src/kernels/vulkan/*.comp; tools/build_vulkan.sh compiles them
// into src/kernels/vulkan/vulkan_spirv.h (generated, not committed).
#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#include "metal_bridge.h"
#include "bc_bridge_common.h"

// ---------------------------------------------------------------------------------------------
// Dynamic Vulkan loading

typedef struct {
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr;
    PFN_vkCreateInstance CreateInstance;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkCreateDevice CreateDevice;
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
} bc_vk_inst;

#define BC_DEV_FUNCS(X)                                                                  \
    X(DestroyDevice, vkDestroyDevice)                                                    \
    X(GetDeviceQueue, vkGetDeviceQueue)                                                  \
    X(DeviceWaitIdle, vkDeviceWaitIdle)                                                  \
    X(CreateCommandPool, vkCreateCommandPool)                                            \
    X(DestroyCommandPool, vkDestroyCommandPool)                                          \
    X(AllocateCommandBuffers, vkAllocateCommandBuffers)                                  \
    X(FreeCommandBuffers, vkFreeCommandBuffers)                                          \
    X(BeginCommandBuffer, vkBeginCommandBuffer)                                          \
    X(EndCommandBuffer, vkEndCommandBuffer)                                              \
    X(QueueSubmit, vkQueueSubmit)                                                        \
    X(QueueWaitIdle, vkQueueWaitIdle)                                                    \
    X(CreateBuffer, vkCreateBuffer)                                                      \
    X(DestroyBuffer, vkDestroyBuffer)                                                    \
    X(GetBufferMemoryRequirements, vkGetBufferMemoryRequirements)                        \
    X(BindBufferMemory, vkBindBufferMemory)                                              \
    X(AllocateMemory, vkAllocateMemory)                                                  \
    X(FreeMemory, vkFreeMemory)                                                          \
    X(MapMemory, vkMapMemory)                                                            \
    X(UnmapMemory, vkUnmapMemory)                                                        \
    X(FlushMappedMemoryRanges, vkFlushMappedMemoryRanges)                                \
    X(InvalidateMappedMemoryRanges, vkInvalidateMappedMemoryRanges)                      \
    X(CreateFence, vkCreateFence)                                                        \
    X(DestroyFence, vkDestroyFence)                                                      \
    X(WaitForFences, vkWaitForFences)                                                    \
    X(ResetFences, vkResetFences)                                                        \
    X(CreateDescriptorSetLayout, vkCreateDescriptorSetLayout)                            \
    X(DestroyDescriptorSetLayout, vkDestroyDescriptorSetLayout)                          \
    X(CreatePipelineLayout, vkCreatePipelineLayout)                                      \
    X(DestroyPipelineLayout, vkDestroyPipelineLayout)                                    \
    X(CreateShaderModule, vkCreateShaderModule)                                          \
    X(DestroyShaderModule, vkDestroyShaderModule)                                        \
    X(CreateComputePipelines, vkCreateComputePipelines)                                  \
    X(DestroyPipeline, vkDestroyPipeline)                                                \
    X(CreateDescriptorPool, vkCreateDescriptorPool)                                      \
    X(DestroyDescriptorPool, vkDestroyDescriptorPool)                                    \
    X(AllocateDescriptorSets, vkAllocateDescriptorSets)                                  \
    X(UpdateDescriptorSets, vkUpdateDescriptorSets)                                      \
    X(CmdBindPipeline, vkCmdBindPipeline)                                                \
    X(CmdBindDescriptorSets, vkCmdBindDescriptorSets)                                    \
    X(CmdPushConstants, vkCmdPushConstants)                                              \
    X(CmdDispatch, vkCmdDispatch)                                                        \
    X(CmdPipelineBarrier, vkCmdPipelineBarrier)                                          \
    X(CreateQueryPool, vkCreateQueryPool)                                                \
    X(DestroyQueryPool, vkDestroyQueryPool)                                              \
    X(GetQueryPoolResults, vkGetQueryPoolResults)                                        \
    X(CmdWriteTimestamp, vkCmdWriteTimestamp)                                            \
    X(CmdResetQueryPool, vkCmdResetQueryPool)

typedef struct {
#define X(field, name) PFN_##name field;
    BC_DEV_FUNCS(X)
#undef X
} bc_vk_dev;

static bc_vk_inst g_vi;
static pthread_once_t g_vk_once = PTHREAD_ONCE_INIT;
static char g_vk_load_err[256];

static void bc_load_vulkan(void) {
    void *so = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) {
        snprintf(g_vk_load_err, sizeof g_vk_load_err, "no Vulkan loader (cannot load libvulkan.so.1)");
        return;
    }
    *(void **)&g_vi.GetInstanceProcAddr = dlsym(so, "vkGetInstanceProcAddr");
    if (!g_vi.GetInstanceProcAddr) {
        snprintf(g_vk_load_err, sizeof g_vk_load_err, "libvulkan.so.1 has no vkGetInstanceProcAddr");
        return;
    }
    g_vi.CreateInstance = (PFN_vkCreateInstance)g_vi.GetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    if (!g_vi.CreateInstance) {
        snprintf(g_vk_load_err, sizeof g_vk_load_err, "libvulkan.so.1 has no vkCreateInstance");
        return;
    }
}

static _Thread_local char bc_err[2048];
static int32_t bc_fail(const char *msg) {
    snprintf(bc_err, sizeof bc_err, "%s", msg ? msg : "unknown error");
    return -1;
}
static int32_t bc_fail_vk(VkResult r, const char *what) {
    snprintf(bc_err, sizeof bc_err, "%s: Vulkan error %d", what, (int)r);
    return -1;
}

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(bc_err);
    size_t k = n < len ? n : len;
    if (k) memcpy(buf, bc_err, k);
    return (uint64_t)k;
}

// ---------------------------------------------------------------------------------------------
// Embedded compute pipelines

typedef struct {
    const char *name;
    const uint32_t *code;
    size_t words;
} bc_shader;

#if !__has_include("kernels/vulkan/vulkan_spirv.h")
#error "missing generated Vulkan shaders: run bash tools/build_vulkan.sh before blood build"
#endif
#include "kernels/vulkan/vulkan_spirv.h"

static const bc_shader *bc_find_shader(const char *name) {
    for (size_t i = 0; i < sizeof bc_shaders / sizeof bc_shaders[0]; i++)
        if (strcmp(bc_shaders[i].name, name) == 0) return &bc_shaders[i];
    return NULL;
}

// ---------------------------------------------------------------------------------------------
// Handles and objects

enum { BC_SLOTS = 31, BC_WORDS = 64 };
enum { BC_DEV = 0xB1D1, BC_QUEUE, BC_BUF, BC_LIB, BC_PIPE, BC_CB, BC_ENC };

typedef struct bc_dev bc_dev;
typedef struct bc_queue bc_queue;
typedef struct bc_buf bc_buf;
typedef struct bc_lib bc_lib;
typedef struct bc_pipe bc_pipe;
typedef struct bc_cb bc_cb;
typedef struct bc_enc bc_enc;

struct bc_dev {
    uint32_t kind;
    atomic_uint refs;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem;
    bc_vk_dev vk;
    uint32_t subgroup_size;
    uint32_t mem_type_idx;
    int host_coherent;
    uint64_t total_mem;
    uint64_t max_buffer;
    uint64_t min_ssbo_align;
    _Atomic uint64_t allocated;
    uint64_t t_enc_ns;
    uint64_t t_gpu_ns;
    uint64_t t_cbs;
    uint32_t ts_valid;
    float ts_period;
    int has_ext_host_mem;
    uint64_t ext_host_align;
    PFN_vkGetMemoryHostPointerPropertiesEXT GetMemoryHostPointerPropertiesEXT;
    char name[256];
};

struct bc_queue {
    uint32_t kind;
    bc_dev *dev;
};

struct bc_buf {
    uint32_t kind;
    bc_dev *dev;
    VkBuffer vkbuf;
    VkDeviceMemory mem;
    uint8_t *map;
    uint64_t len;      // logical length
    uint64_t alloc_len; // padded length (len + 8 guard bytes)
    int host_coherent;
    int is_file;
    int imported;
    void *host_mmap;
    size_t host_mmap_len;
};

struct bc_lib {
    uint32_t kind;
    atomic_uint refs;
    bc_dev *dev;
};

typedef struct {
    uint32_t n_args;
    uint32_t arg_bytes[BC_SLOTS];
    uint32_t words_mask;
    uint32_t req_tx, req_ty, req_tz;
    uint32_t nbuf;
    uint32_t bufs[8];
    uint32_t nparam;
    uint32_t param_idx[2];
    uint32_t param_words[2];
    uint32_t param_off[2];
    uint32_t shared_bytes;
    uint32_t max_threads;
} bc_contract;

struct bc_pipe {
    uint32_t kind;
    bc_lib *lib;
    bc_dev *dev;
    VkPipeline pipeline;
    VkPipelineLayout layout;
    VkDescriptorSetLayout dsl;
    const bc_shader *shader;
    char name[64];
    uint32_t consts[5];
    bc_contract contract;
    uint32_t max_threads;
    uint32_t shared_bytes;
};

typedef struct bc_ds_pool {
    VkDescriptorPool pool;
    struct bc_ds_pool *next;
} bc_ds_pool;

struct bc_cb {
    uint32_t kind;
    bc_queue *queue;
    bc_dev *dev;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    bc_ds_pool *pools;
    bc_ds_pool *cur_pool;
    int begun;
    int submitted;
    uint64_t start_ns;
    uint64_t begin_ns;
    uint64_t end_ns;
    int waited;
    int last_barrier;
    // Optional per-dispatch timestamp profile (BCPP_PROF=1 on persistent buffers).
    int prof;
    VkQueryPool qpool;
    uint32_t qn;
    uint32_t qcap;
    uint64_t *qres;
    char (*qlabel)[64];
    int qdumped;
};

typedef struct {
    uint32_t bytes; // 0 when not bound
    int is_words;
    bc_buf *buf;
    uint64_t off;
    uint32_t words[BC_WORDS];
} bc_slot;

struct bc_enc {
    uint32_t kind;
    bc_cb *cb;
    bc_pipe *pipe;
    uint32_t shared_bytes;
    bc_slot slots[BC_SLOTS];
};

static void bc_cb_free_pools(bc_dev *d, bc_cb *c) {
    for (bc_ds_pool *pl = c->pools; pl; ) {
        bc_ds_pool *nx = pl->next;
        d->vk.DestroyDescriptorPool(d->dev, pl->pool, NULL);
        free(pl);
        pl = nx;
    }
    c->pools = NULL;
}

static void *bc_get(uint64_t h, uint32_t kind) {
    void *p = (void *)(uintptr_t)h;
    return p && *(uint32_t *)p == kind ? p : NULL;
}
static uint64_t bc_handle(void *p) { return (uint64_t)(uintptr_t)p; }
static uint64_t bc_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

// Reads the recorded per-dispatch timestamps and prints an aggregated profile:
// per (kernel, shape): count, total ms, avg us, and GB/s where bytes are known.
static void bc_cb_prof_dump(bc_cb *c) {
    if (!c->prof || c->qdumped || !c->qres || c->qn == 0) return;
    c->qdumped = 1;
    bc_dev *d = c->dev;
    uint32_t n = c->qn;
    // Stamps 0..n: n dispatch durations are the diffs of consecutive stamps.
    VkResult r = d->vk.GetQueryPoolResults(d->dev, c->qpool, 0, n + 1, (n + 1) * sizeof(uint64_t),
                                            c->qres, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "BCPP_PROF get results failed %d\n", (int)r);
        return;
    }
    enum { MAXG = 256 };
    static char labels[MAXG][64];
    static uint64_t tot[MAXG];
    static uint32_t cnt[MAXG];
    static double bytes[MAXG];
    uint32_t ng = 0;
    double period = (double)d->ts_period;
    if (getenv("BCPP_PROF_RAW")) {
        fprintf(stderr, "BCPP_PROF_RAW ts_valid=%u period=%.3f n=%u\n", d->ts_valid, period, n);
        for (uint32_t i = 0; i <= n && i < 8; i++)
            fprintf(stderr, "BCPP_PROF_RAW %u %llx %s\n", i,
                    (unsigned long long)c->qres[i], i < n ? c->qlabel[i] : "<end>");
    }
    // Timestamps only guarantee their low `ts_valid` bits; mask before subtracting and
    // keep the delta wrap-safe within the valid window.
    uint64_t tmask = d->ts_valid >= 64 ? ~0ULL : ((1ULL << d->ts_valid) - 1ULL);
    uint64_t t_first = c->qres[0] & tmask;
    uint64_t t_last = c->qres[n] & tmask;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t a = c->qres[i] & tmask, b = c->qres[i + 1] & tmask;
        uint64_t dur = (b - a) & tmask;
        if (dur > tmask / 2) dur = 0; // counter wrapped / invalid pair
        uint32_t k = 0;
        for (; k < ng; k++) {
            if (strcmp(labels[k], c->qlabel[i]) == 0) break;
        }
        if (k == ng) {
            if (ng >= MAXG) continue;
            snprintf(labels[ng], 64, "%s", c->qlabel[i]);
            tot[ng] = 0;
            cnt[ng] = 0;
            bytes[ng] = 0.0;
            uint32_t ni = 0, no = 0, rb = 0;
            if (sscanf(c->qlabel[i], "mul_mm_dec_%*[^ ] %ux%u rb%u", &ni, &no, &rb) == 3) {
                bytes[ng] = (double)no * (double)rb;
            }
            ng++;
        }
        tot[k] += dur;
        cnt[k] += 1;
    }
    uint64_t span_ticks = (t_last - t_first) & tmask;
    if (span_ticks > tmask / 2) span_ticks = 0;
    double span_ms = (double)span_ticks * period / 1e6;
    fprintf(stderr, "BCPP_PROF dispatches=%u span_ms=%.3f\n", n, span_ms);
    // Insertion sort by total duration desc.
    uint32_t order[MAXG];
    for (uint32_t i = 0; i < ng; i++) order[i] = i;
    for (uint32_t i = 1; i < ng; i++) {
        uint32_t v = order[i];
        uint32_t j = i;
        while (j > 0 && tot[order[j - 1]] < tot[v]) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = v;
    }
    for (uint32_t oi = 0; oi < ng; oi++) {
        uint32_t k = order[oi];
        double ms = (double)tot[k] * period / 1e6;
        double avg_us = cnt[k] ? (double)tot[k] * period / 1e3 / (double)cnt[k] : 0.0;
        double gbs = 0.0;
        if (bytes[k] > 0.0 && tot[k] > 0) {
            gbs = bytes[k] * (double)cnt[k] / ((double)tot[k] * period); // bytes / ns = GB/s (1e9)
        }
        fprintf(stderr, "BCPP_PROF %-44s n=%3u tot=%7.3f ms (%4.1f%%) avg=%6.1f us%s",
                labels[k], cnt[k], ms, span_ms > 0 ? 100.0 * ms / span_ms : 0.0, avg_us,
                bytes[k] > 0.0 ? "" : "\n");
        if (bytes[k] > 0.0)
            fprintf(stderr, " %.1f GB/s\n", gbs);
    }
}

static bc_dev *bc_dev_ref(bc_dev *d) {
    atomic_fetch_add(&d->refs, 1);
    return d;
}
static void bc_dev_unref(bc_dev *d) {
    if (!d) return;
    if (atomic_fetch_sub(&d->refs, 1) != 1) return;
    if (d->dev) {
        d->vk.DeviceWaitIdle(d->dev);
        d->vk.DestroyDevice(d->dev, NULL);
    }
    if (d->inst) g_vi.DestroyInstance(d->inst, NULL);
    free(d);
}
static void bc_lib_unref(bc_lib *l) {
    if (!l) return;
    if (atomic_fetch_sub(&l->refs, 1) != 1) return;
    bc_dev_unref(l->dev);
    free(l);
}

// ---------------------------------------------------------------------------------------------
// Device open

typedef struct {
    uint32_t family;
    uint32_t queue_count;
    VkQueueFlags flags;
} bc_qinfo;

static int bc_choose_queue(VkPhysicalDevice pd, uint32_t *out_n, bc_qinfo *out) {
    uint32_t n = 0;
    g_vi.GetPhysicalDeviceQueueFamilyProperties(pd, &n, NULL);
    if (n == 0 || n > 64) return 0;
    VkQueueFamilyProperties props[64];
    g_vi.GetPhysicalDeviceQueueFamilyProperties(pd, &n, props);
    if (out_n) *out_n = n;
    int best = -1;
    for (uint32_t i = 0; i < n; i++) {
        if (props[i].queueCount == 0) continue;
        VkQueueFlags f = props[i].queueFlags;
        if ((f & VK_QUEUE_COMPUTE_BIT) && (f & VK_QUEUE_GRAPHICS_BIT)) { best = (int)i; break; }
    }
    if (best < 0) {
        for (uint32_t i = 0; i < n; i++) {
            if (props[i].queueCount > 0 && (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { best = (int)i; break; }
        }
    }
    if (best < 0) return 0;
    if (out) {
        out->family = (uint32_t)best;
        out->queue_count = props[best].queueCount;
        out->flags = props[best].queueFlags;
    }
    return 1;
}

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    pthread_once(&g_vk_once, bc_load_vulkan);
    if (g_vk_load_err[0]) return bc_fail(g_vk_load_err);

    VkApplicationInfo ai = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "bcpp-vulkan",
        .applicationVersion = 1,
        .pEngineName = "bcpp-vulkan",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &ai,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = g_vi.CreateInstance(&ici, NULL, &inst);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkCreateInstance");

#define LOAD_INST(field, name)                                                         \
    do {                                                                               \
        g_vi.field = (PFN_##name)g_vi.GetInstanceProcAddr(inst, #name);                \
        if (!g_vi.field) {                                                             \
            g_vi.DestroyInstance(inst, NULL);                                          \
            return bc_fail("Vulkan loader is missing " #name);                        \
        }                                                                              \
    } while (0)
    LOAD_INST(DestroyInstance, vkDestroyInstance);
    LOAD_INST(EnumeratePhysicalDevices, vkEnumeratePhysicalDevices);
    LOAD_INST(GetPhysicalDeviceProperties, vkGetPhysicalDeviceProperties);
    LOAD_INST(GetPhysicalDeviceProperties2, vkGetPhysicalDeviceProperties2);
    LOAD_INST(GetPhysicalDeviceQueueFamilyProperties, vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(GetPhysicalDeviceMemoryProperties, vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(CreateDevice, vkCreateDevice);
    LOAD_INST(GetDeviceProcAddr, vkGetDeviceProcAddr);
#undef LOAD_INST
    g_vi.EnumerateDeviceExtensionProperties =
        (PFN_vkEnumerateDeviceExtensionProperties)g_vi.GetInstanceProcAddr(inst, "vkEnumerateDeviceExtensionProperties");

    uint32_t npd = 0;
    r = g_vi.EnumeratePhysicalDevices(inst, &npd, NULL);
    if (r != VK_SUCCESS || npd == 0) {
        g_vi.DestroyInstance(inst, NULL);
        return bc_fail("no Vulkan physical device found");
    }
    if (npd > 32) npd = 32;
    VkPhysicalDevice pds[32];
    r = g_vi.EnumeratePhysicalDevices(inst, &npd, pds);
    if (r != VK_SUCCESS || npd == 0) {
        g_vi.DestroyInstance(inst, NULL);
        return bc_fail("no Vulkan physical device found");
    }
    int best = -1;
    int best_rank = 100;
    bc_qinfo best_q = {0};
    for (uint32_t i = 0; i < npd; i++) {
        VkPhysicalDeviceProperties p;
        g_vi.GetPhysicalDeviceProperties(pds[i], &p);
        bc_qinfo q;
        if (!bc_choose_queue(pds[i], NULL, &q)) continue;
        int rank;
        switch (p.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: rank = 0; break;
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: rank = 1; break;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: rank = 2; break;
            case VK_PHYSICAL_DEVICE_TYPE_OTHER: rank = 3; break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU: rank = 4; break;
            default: rank = 5; break;
        }
        if (rank < best_rank) { best_rank = rank; best = (int)i; best_q = q; }
    }
    if (best < 0) {
        g_vi.DestroyInstance(inst, NULL);
        return bc_fail("no Vulkan device with a compute queue found");
    }
    VkPhysicalDevice pd = pds[best];
    VkPhysicalDeviceProperties props;
    g_vi.GetPhysicalDeviceProperties(pd, &props);
    VkPhysicalDeviceMemoryProperties mem;
    g_vi.GetPhysicalDeviceMemoryProperties(pd, &mem);

    // Optional VK_EXT_external_memory_host for zero-copy mmap weight import.
    // BCPP_NO_HOST_IMPORT=1 forces the streaming-pread path (also used in tests).
    int has_ext_host_mem = 0;
    uint64_t ext_host_align = 4096;
    const char *no_host = getenv("BCPP_NO_HOST_IMPORT");
    if (g_vi.EnumerateDeviceExtensionProperties && !(no_host && no_host[0])) {
        uint32_t ec = 0;
        if (g_vi.EnumerateDeviceExtensionProperties(pd, NULL, &ec, NULL) == VK_SUCCESS && ec > 0) {
            if (ec > 512) ec = 512;
            VkExtensionProperties *exts = calloc(ec, sizeof *exts);
            if (exts && g_vi.EnumerateDeviceExtensionProperties(pd, NULL, &ec, exts) == VK_SUCCESS) {
                for (uint32_t i = 0; i < ec; i++) {
                    if (strcmp(exts[i].extensionName, "VK_EXT_external_memory_host") == 0) {
                        has_ext_host_mem = 1;
                        break;
                    }
                }
            }
            free(exts);
        }
    }

    // Subgroup size (Vulkan 1.1) + imported host pointer alignment.
    uint32_t subgroup_size = 32;
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hprops = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
    };
    if (g_vi.GetPhysicalDeviceProperties2) {
        VkPhysicalDeviceSubgroupProperties sg = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            .pNext = has_ext_host_mem ? &hprops : NULL,
        };
        VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sg,
        };
        g_vi.GetPhysicalDeviceProperties2(pd, &p2);
        if (sg.subgroupSize) subgroup_size = sg.subgroupSize;
    }
    if (has_ext_host_mem && hprops.minImportedHostPointerAlignment)
        ext_host_align = hprops.minImportedHostPointerAlignment;
    if (subgroup_size != 32) {
        g_vi.DestroyInstance(inst, NULL);
        return bc_fail("Vulkan compute device must have subgroupSize == 32");
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = best_q.family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceFeatures feats;
    memset(&feats, 0, sizeof feats);
    const char *host_ext_name = "VK_EXT_external_memory_host";
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = has_ext_host_mem ? 1u : 0u,
        .ppEnabledExtensionNames = has_ext_host_mem ? &host_ext_name : NULL,
        .pEnabledFeatures = &feats,
    };
    VkDevice dev = VK_NULL_HANDLE;
    r = g_vi.CreateDevice(pd, &dci, NULL, &dev);
    if (r != VK_SUCCESS) {
        g_vi.DestroyInstance(inst, NULL);
        return bc_fail_vk(r, "vkCreateDevice");
    }

    bc_dev *d = calloc(1, sizeof *d);
    if (!d) {
        PFN_vkDestroyDevice destroy = (PFN_vkDestroyDevice)g_vi.GetDeviceProcAddr(dev, "vkDestroyDevice");
        if (destroy) destroy(dev, NULL);
        g_vi.DestroyInstance(inst, NULL);
        return bc_fail("out of memory");
    }
    d->kind = BC_DEV;
    atomic_store(&d->refs, 1);
    d->inst = inst;
    d->phys = pd;
    d->dev = dev;
    d->qfam = best_q.family;
    d->props = props;
    d->mem = mem;
    {
        uint32_t nq = 0;
        g_vi.GetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
        VkQueueFamilyProperties qprops[64];
        if (nq > 64) nq = 64;
        g_vi.GetPhysicalDeviceQueueFamilyProperties(pd, &nq, qprops);
        d->ts_valid = best_q.family < nq ? qprops[best_q.family].timestampValidBits : 0;
        d->ts_period = props.limits.timestampPeriod;
    }
    d->subgroup_size = subgroup_size;
    if (has_ext_host_mem) {
        PFN_vkGetMemoryHostPointerPropertiesEXT fn =
            (PFN_vkGetMemoryHostPointerPropertiesEXT)g_vi.GetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT");
        if (fn && ext_host_align >= 64 && (ext_host_align & (ext_host_align - 1)) == 0) {
            d->has_ext_host_mem = 1;
            d->ext_host_align = ext_host_align;
            d->GetMemoryHostPointerPropertiesEXT = fn;
        }
    }
    size_t nlen = strlen(props.deviceName);
    if (nlen >= sizeof d->name) nlen = sizeof d->name - 1;
    memcpy(d->name, props.deviceName, nlen);
    d->name[nlen] = 0;

#define LOAD_DEV(field, name)                                                          \
    do {                                                                               \
        d->vk.field = (PFN_##name)g_vi.GetDeviceProcAddr(dev, #name);                  \
        if (!d->vk.field) {                                                            \
            snprintf(bc_err, sizeof bc_err, "Vulkan device missing " #name);           \
            if (d->vk.DestroyDevice) d->vk.DestroyDevice(dev, NULL);                   \
            g_vi.DestroyInstance(inst, NULL);                                          \
            free(d);                                                                   \
            return -1;                                                                 \
        }                                                                              \
    } while (0)
    d->vk.DestroyDevice = (PFN_vkDestroyDevice)g_vi.GetDeviceProcAddr(dev, "vkDestroyDevice");
    d->vk.GetDeviceQueue = (PFN_vkGetDeviceQueue)g_vi.GetDeviceProcAddr(dev, "vkGetDeviceQueue");
    if (!d->vk.DestroyDevice || !d->vk.GetDeviceQueue) {
        snprintf(bc_err, sizeof bc_err, "Vulkan device missing core functions");
        if (d->vk.DestroyDevice) d->vk.DestroyDevice(dev, NULL);
        g_vi.DestroyInstance(inst, NULL);
        free(d);
        return -1;
    }
    LOAD_DEV(DeviceWaitIdle, vkDeviceWaitIdle);
    LOAD_DEV(CreateCommandPool, vkCreateCommandPool);
    LOAD_DEV(DestroyCommandPool, vkDestroyCommandPool);
    LOAD_DEV(AllocateCommandBuffers, vkAllocateCommandBuffers);
    LOAD_DEV(FreeCommandBuffers, vkFreeCommandBuffers);
    LOAD_DEV(BeginCommandBuffer, vkBeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer, vkEndCommandBuffer);
    LOAD_DEV(QueueSubmit, vkQueueSubmit);
    LOAD_DEV(QueueWaitIdle, vkQueueWaitIdle);
    LOAD_DEV(CreateBuffer, vkCreateBuffer);
    LOAD_DEV(DestroyBuffer, vkDestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements, vkGetBufferMemoryRequirements);
    LOAD_DEV(BindBufferMemory, vkBindBufferMemory);
    LOAD_DEV(AllocateMemory, vkAllocateMemory);
    LOAD_DEV(FreeMemory, vkFreeMemory);
    LOAD_DEV(MapMemory, vkMapMemory);
    LOAD_DEV(UnmapMemory, vkUnmapMemory);
    LOAD_DEV(FlushMappedMemoryRanges, vkFlushMappedMemoryRanges);
    LOAD_DEV(InvalidateMappedMemoryRanges, vkInvalidateMappedMemoryRanges);
    LOAD_DEV(CreateFence, vkCreateFence);
    LOAD_DEV(DestroyFence, vkDestroyFence);
    LOAD_DEV(WaitForFences, vkWaitForFences);
    LOAD_DEV(ResetFences, vkResetFences);
    LOAD_DEV(CreateDescriptorSetLayout, vkCreateDescriptorSetLayout);
    LOAD_DEV(DestroyDescriptorSetLayout, vkDestroyDescriptorSetLayout);
    LOAD_DEV(CreatePipelineLayout, vkCreatePipelineLayout);
    LOAD_DEV(DestroyPipelineLayout, vkDestroyPipelineLayout);
    LOAD_DEV(CreateShaderModule, vkCreateShaderModule);
    LOAD_DEV(DestroyShaderModule, vkDestroyShaderModule);
    LOAD_DEV(CreateComputePipelines, vkCreateComputePipelines);
    LOAD_DEV(DestroyPipeline, vkDestroyPipeline);
    LOAD_DEV(CreateDescriptorPool, vkCreateDescriptorPool);
    LOAD_DEV(DestroyDescriptorPool, vkDestroyDescriptorPool);
    LOAD_DEV(AllocateDescriptorSets, vkAllocateDescriptorSets);
    LOAD_DEV(UpdateDescriptorSets, vkUpdateDescriptorSets);
    LOAD_DEV(CmdBindPipeline, vkCmdBindPipeline);
    LOAD_DEV(CmdBindDescriptorSets, vkCmdBindDescriptorSets);
    LOAD_DEV(CmdPushConstants, vkCmdPushConstants);
    LOAD_DEV(CmdDispatch, vkCmdDispatch);
    LOAD_DEV(CmdPipelineBarrier, vkCmdPipelineBarrier);
    LOAD_DEV(CreateQueryPool, vkCreateQueryPool);
    LOAD_DEV(DestroyQueryPool, vkDestroyQueryPool);
    LOAD_DEV(GetQueryPoolResults, vkGetQueryPoolResults);
    LOAD_DEV(CmdWriteTimestamp, vkCmdWriteTimestamp);
    LOAD_DEV(CmdResetQueryPool, vkCmdResetQueryPool);
#undef LOAD_DEV

    d->vk.GetDeviceQueue(dev, best_q.family, 0, &d->queue);

    // Choose memory type for storage buffers: host visible + coherent, preferring device local.
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 64,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer tmp = VK_NULL_HANDLE;
    r = d->vk.CreateBuffer(dev, &bci, NULL, &tmp);
    if (r != VK_SUCCESS) { bc_release(bc_handle(d)); return bc_fail_vk(r, "vkCreateBuffer"); }
    VkMemoryRequirements req;
    d->vk.GetBufferMemoryRequirements(dev, tmp, &req);
    d->vk.DestroyBuffer(dev, tmp, NULL);
    uint32_t chosen = UINT32_MAX;
    for (int pass = 0; pass < 4 && chosen == UINT32_MAX; pass++) {
        VkMemoryPropertyFlags want =
            pass == 0 ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            : pass == 1 ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            : pass == 2 ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                        : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        for (uint32_t i = 0; i < mem.memoryTypeCount; i++) {
            if (!(req.memoryTypeBits & (1u << i))) continue;
            if ((mem.memoryTypes[i].propertyFlags & want) == want) { chosen = i; break; }
        }
    }
    if (chosen == UINT32_MAX) { bc_release(bc_handle(d)); return bc_fail("no host-visible Vulkan memory type"); }
    d->mem_type_idx = chosen;
    d->host_coherent = (mem.memoryTypes[chosen].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    d->min_ssbo_align = props.limits.minStorageBufferOffsetAlignment ? props.limits.minStorageBufferOffsetAlignment : 1;
    d->max_buffer = props.limits.maxStorageBufferRange;
    uint64_t total = 0;
    for (uint32_t i = 0; i < mem.memoryHeapCount; i++) {
        if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) total += mem.memoryHeaps[i].size;
    }
    if (!total) total = mem.memoryHeaps[0].size;
    d->total_mem = total;
    atomic_store(&d->allocated, 0);

    bc_queue *q = calloc(1, sizeof *q);
    if (!q) { bc_release(bc_handle(d)); return bc_fail("out of memory"); }
    q->kind = BC_QUEUE;
    q->dev = bc_dev_ref(d);
    *out_dev = bc_handle(d);
    *out_queue = bc_handle(q);
    return 0;
}

uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return 0;
    switch (what) {
        case 0: return d->max_buffer;
        case 1: return d->total_mem;
        case 2: return atomic_load(&d->allocated);
        case 3: return 0; // Apple9 family does not apply to Vulkan here
        case 5: return (uint64_t)getpagesize();
        default: return 0;
    }
}

// ---------------------------------------------------------------------------------------------
// Buffers and files

static void bc_flush_buf(bc_buf *b, uint64_t off, uint64_t len) {
    if (!b || b->host_coherent || !b->dev || !b->map) return;
    if (off > b->alloc_len) off = b->alloc_len;
    if (len > b->alloc_len - off) len = b->alloc_len - off;
    if (!len) return;
    VkMappedMemoryRange r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = b->mem,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    (void)off; (void)len;
    b->dev->vk.FlushMappedMemoryRanges(b->dev->dev, 1, &r);
}
static void bc_invalidate_buf(bc_buf *b) {
    if (!b || b->host_coherent || !b->dev || !b->map) return;
    VkMappedMemoryRange r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = b->mem,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    b->dev->vk.InvalidateMappedMemoryRanges(b->dev->dev, 1, &r);
}

static int32_t bc_buf_alloc_raw(bc_dev *d, uint64_t len, int zero, bc_buf **out) {
    if (d->max_buffer < 8 || len > d->max_buffer - 8) return bc_fail("buffer too large for Vulkan storage range");
    uint64_t alloc_len = len + 8;
    if (alloc_len < 8) alloc_len = 8;
    bc_buf *b = calloc(1, sizeof *b);
    if (!b) return bc_fail("out of memory");
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = alloc_len,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = d->vk.CreateBuffer(d->dev, &bci, NULL, &b->vkbuf);
    if (r != VK_SUCCESS) { free(b); return bc_fail_vk(r, "vkCreateBuffer"); }
    VkMemoryRequirements req;
    d->vk.GetBufferMemoryRequirements(d->dev, b->vkbuf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = d->mem_type_idx,
    };
    r = d->vk.AllocateMemory(d->dev, &mai, NULL, &b->mem);
    if (r != VK_SUCCESS) {
        d->vk.DestroyBuffer(d->dev, b->vkbuf, NULL);
        free(b);
        return bc_fail_vk(r, "vkAllocateMemory");
    }
    r = d->vk.BindBufferMemory(d->dev, b->vkbuf, b->mem, 0);
    if (r != VK_SUCCESS) {
        d->vk.FreeMemory(d->dev, b->mem, NULL);
        d->vk.DestroyBuffer(d->dev, b->vkbuf, NULL);
        free(b);
        return bc_fail_vk(r, "vkBindBufferMemory");
    }
    void *map = NULL;
    r = d->vk.MapMemory(d->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &map);
    if (r != VK_SUCCESS) {
        d->vk.FreeMemory(d->dev, b->mem, NULL);
        d->vk.DestroyBuffer(d->dev, b->vkbuf, NULL);
        free(b);
        return bc_fail_vk(r, "vkMapMemory");
    }
    b->kind = BC_BUF;
    b->dev = bc_dev_ref(d);
    b->map = map;
    b->len = len;
    b->alloc_len = alloc_len;
    b->host_coherent = d->host_coherent;
    if (zero) {
        memset(b->map, 0, req.size);
        bc_flush_buf(b, 0, alloc_len);
    }
    atomic_fetch_add(&d->allocated, len);
    *out = b;
    return 0;
}

static int32_t bc_buf_alloc(bc_dev *d, uint64_t len, bc_buf **out) {
    return bc_buf_alloc_raw(d, len, 1, out);
}

int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    bc_buf *b = NULL;
    if (bc_buf_alloc(d, len, &b) != 0) return -1;
    *out_buf = bc_handle(b);
    return 0;
}

// Imports a read-only host mmap straight into Vulkan via VK_EXT_external_memory_host:
// no copy, pages stay file-backed and reclaimable by the OS.
static int32_t bc_try_import_host_mmap(bc_dev *d, void *m, size_t map_len, size_t file_len, bc_buf **out) {
    if (!d->has_ext_host_mem || !d->GetMemoryHostPointerPropertiesEXT) return -1;
    if (file_len == 0 || file_len > UINT64_MAX - 8 || map_len < file_len + 8) return -1;
    if (map_len > d->props.limits.maxStorageBufferRange) return -1;
    uint64_t align = d->ext_host_align ? d->ext_host_align : (uint64_t)getpagesize();
    if (((uintptr_t)m & (align - 1)) != 0 || (map_len & (align - 1)) != 0) return -1;
    VkMemoryHostPointerPropertiesEXT hp = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
    };
    VkResult r = d->GetMemoryHostPointerPropertiesEXT(
        d->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, m, &hp);
    if (r != VK_SUCCESS || !hp.memoryTypeBits) return -1;
    VkExternalMemoryBufferCreateInfo emb = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &emb,
        .size = map_len,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer vkbuf = VK_NULL_HANDLE;
    r = d->vk.CreateBuffer(d->dev, &bci, NULL, &vkbuf);
    if (r != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    d->vk.GetBufferMemoryRequirements(d->dev, vkbuf, &req);
    if (req.size > map_len || (req.alignment > 0 && ((uintptr_t)m % req.alignment) != 0)) {
        d->vk.DestroyBuffer(d->dev, vkbuf, NULL);
        return -1;
    }
    uint32_t valid = req.memoryTypeBits & hp.memoryTypeBits;
    uint32_t mt = UINT32_MAX;
    // Prefer device-local + host-coherent; the mmap is read-only so coherence is required.
    for (int pass = 0; pass < 2 && mt == UINT32_MAX; pass++) {
        for (uint32_t i = 0; i < d->mem.memoryTypeCount; i++) {
            if (!(valid & (1u << i))) continue;
            VkMemoryPropertyFlags f = d->mem.memoryTypes[i].propertyFlags;
            if (!(f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) continue;
            if (pass == 0 && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
            mt = i;
            break;
        }
    }
    if (mt == UINT32_MAX) { d->vk.DestroyBuffer(d->dev, vkbuf, NULL); return -1; }
    VkImportMemoryHostPointerInfoEXT imp = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = m,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &imp,
        .allocationSize = map_len,
        .memoryTypeIndex = mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    r = d->vk.AllocateMemory(d->dev, &mai, NULL, &mem);
    if (r != VK_SUCCESS) { d->vk.DestroyBuffer(d->dev, vkbuf, NULL); return -1; }
    r = d->vk.BindBufferMemory(d->dev, vkbuf, mem, 0);
    if (r != VK_SUCCESS) {
        d->vk.FreeMemory(d->dev, mem, NULL);
        d->vk.DestroyBuffer(d->dev, vkbuf, NULL);
        return -1;
    }
    bc_buf *b = calloc(1, sizeof *b);
    if (!b) {
        d->vk.FreeMemory(d->dev, mem, NULL);
        d->vk.DestroyBuffer(d->dev, vkbuf, NULL);
        return -1;
    }
    b->kind = BC_BUF;
    b->dev = bc_dev_ref(d);
    b->vkbuf = vkbuf;
    b->mem = mem;
    b->map = (uint8_t *)m;
    b->len = file_len;
    b->alloc_len = map_len;
    b->host_coherent = 1;
    b->is_file = 1;
    b->imported = 1;
    b->host_mmap = m;
    b->host_mmap_len = map_len;
    atomic_fetch_add(&d->allocated, file_len);
    *out = b;
    return 0;
}

int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len);
    p[path_len] = 0;
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bc_fail(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return bc_fail("cannot stat model file");
    }
    size_t file_len = (size_t)st.st_size;
    size_t page = (size_t)getpagesize();
    size_t align = d->ext_host_align ? (size_t)d->ext_host_align : page;
    if (align < page) align = page;
    size_t map_len = (file_len + align - 1) & ~(align - 1);
    bc_buf *b = NULL;

    // Path A: zero-copy import of the read-only file mmap (VK_EXT_external_memory_host).
    if (d->has_ext_host_mem && d->GetMemoryHostPointerPropertiesEXT) {
        void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
        if (m != MAP_FAILED) {
            if (bc_try_import_host_mmap(d, m, map_len, file_len, &b) == 0) {
                close(fd);
                *out_buf = bc_handle(b);
                *out_file_len = (uint64_t)file_len;
                return 0;
            }
            munmap(m, map_len);
        }
    }

    // Path B: stream the file directly into the Vulkan buffer (single copy, no second
    // full-file mmap or memset residency).
    if (bc_buf_alloc_raw(d, file_len, 0, &b) != 0) { close(fd); return -1; }
    b->is_file = 1;
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    size_t off = 0;
    while (off < file_len) {
        size_t chunk = file_len - off;
        if (chunk > 4u * 1024u * 1024u) chunk = 4u * 1024u * 1024u;
        ssize_t n = pread(fd, b->map + off, chunk, (off_t)off);
        if (n < 0) {
            if (errno == EINTR) continue;
            int err = errno;
            bc_release(bc_handle(b));
            close(fd);
            return bc_fail(strerror(err));
        }
        if (n == 0) break;
        off += (size_t)n;
    }
    if (off != file_len) {
        bc_release(bc_handle(b));
        close(fd);
        return bc_fail("short read on model file");
    }
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    bc_flush_buf(b, 0, file_len);
    *out_buf = bc_handle(b);
    *out_file_len = (uint64_t)file_len;
    return 0;
}

int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer write without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer write out of range");
    if (b->is_file) return bc_fail("a mapped file is read-only");
    if (len == 0) return 0;
    if (!src) return bc_fail("buffer write without data");
    memcpy(b->map + off, src, len);
    bc_flush_buf(b, off, len);
    return 0;
}

int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer read without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer read out of range");
    if (len == 0) return 0;
    if (!dst) return bc_fail("buffer read without destination");
    bc_invalidate_buf(b);
    memcpy(dst, b->map + off, len);
    return 0;
}

int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    bc_buf *d = bc_get(dst, BC_BUF), *s = bc_get(src, BC_BUF);
    if (!d || !s) return bc_fail("buffer copy without a buffer");
    if (doff > d->len || len > d->len - doff) return bc_fail("buffer copy out of range of the destination");
    if (soff > s->len || len > s->len - soff) return bc_fail("buffer copy out of range of the source");
    if (d->is_file) return bc_fail("a mapped file is read-only");
    if (len == 0) return 0;
    bc_invalidate_buf(s);
    memmove(d->map + doff, s->map + soff, (size_t)len);
    bc_flush_buf(d, doff, len);
    return 0;
}

int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    return bc_disk_free_shared(path, path_len, out_bytes);
}

// ---------------------------------------------------------------------------------------------
// Kernel contracts (same binding layout as src/kernels/cuda/common.cuh)

static int bc_starts(const char *s, const char *p) { return strncmp(s, p, strlen(p)) == 0; }
static int bc_ends(const char *s, const char *p) {
    size_t a = strlen(s), b = strlen(p);
    return a >= b && strcmp(s + a - b, p) == 0;
}
static int bc_qtype_ok(const char *s, size_t n) {
    static const char *const names[] = {"q4_0","q4_1","q4_K","q6_K","q8_0","f16","bf16"};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (strlen(names[i]) == n && strncmp(s, names[i], n) == 0) return 1;
    return 0;
}

static void bc_set_contract(bc_contract *c, uint32_t n_args) {
    memset(c, 0, sizeof *c);
    c->n_args = n_args;
    c->req_tx = 1; c->req_ty = 1; c->req_tz = 1;
    c->max_threads = 1;
}

static int bc_kernel_contract(const char *s, const uint32_t consts[5], bc_contract *c) {
    // All padded ops / matmul kernels take buffers 0..2 and one 4-word param block at 3.
    if (bc_starts(s, "mul_mm_pre_")) {
        size_t n = strlen(s + 11);
        if (!bc_qtype_ok(s + 11, n)) return 0;
        bc_set_contract(c, 4);
        for (int i = 0; i < 3; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[3] = 16;
        c->words_mask = 1u << 3;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 3; c->bufs[0] = 0; c->bufs[1] = 1; c->bufs[2] = 2;
        c->nparam = 1; c->param_idx[0] = 3; c->param_words[0] = 4; c->param_off[0] = 0;
        c->shared_bytes = 32768;
        return 1;
    }
    if (bc_starts(s, "mul_mm_dec_")) {
        const char *t = s + 11;
        const char *rp = strstr(t, "_r");
        if (!rp) return 0;
        size_t tn = (size_t)(rp - t);
        if (!bc_qtype_ok(t, tn)) return 0;
        uint32_t rows = 0;
        int half = 0;
        if (strcmp(rp, "_r1") == 0) rows = 1;
        else if (strcmp(rp, "_r1h") == 0) { rows = 1; half = 1; } // 2 rows/warp (grid-starved shapes)
        else if (strcmp(rp, "_r8") == 0) rows = 8;
        else if (strcmp(rp, "_r16") == 0) rows = 16;
        else return 0;
        (void)half;
        bc_set_contract(c, 4);
        for (int i = 0; i < 3; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[3] = 16;
        c->words_mask = 1u << 3;
        if (rows == 1) c->req_tx = 128;
        else if (rows == 16) c->req_tx = 256;
        else c->req_tx = (tn == 4 && (strncmp(t, "q4_0", 4) == 0 || strncmp(t, "q4_1", 4) == 0)) ? 512 : 256;
        c->max_threads = c->req_tx;
        c->nbuf = 3; c->bufs[0] = 0; c->bufs[1] = 1; c->bufs[2] = 2;
        c->nparam = 1; c->param_idx[0] = 3; c->param_words[0] = 4; c->param_off[0] = 0;
        c->shared_bytes = 0;
        return 1;
    }
    if (strcmp(s, "lfm3_ffn_gu_q4_K_r1") == 0) {
        // Two same-shape q4_K r1 matmuls over one x: 0=w, 1=x, 2=y0, 4=y1, 3=params
        // (n_in, n_out, row_bytes, off0, off1, gx0).
        bc_set_contract(c, 5);
        c->arg_bytes[0] = 8; c->arg_bytes[1] = 8; c->arg_bytes[2] = 8;
        c->arg_bytes[3] = 24;
        c->arg_bytes[4] = 8;
        c->words_mask = 1u << 3;
        c->req_tx = 128; c->max_threads = 128;
        c->nbuf = 4; c->bufs[0] = 0; c->bufs[1] = 1; c->bufs[2] = 2; c->bufs[3] = 4;
        c->nparam = 1; c->param_idx[0] = 3; c->param_words[0] = 6; c->param_off[0] = 0;
        return 1;
    }
    if (bc_starts(s, "embed_")) {
        const char *t = s + 6;
        if (!bc_qtype_ok(t, strlen(t))) return 0;
        bc_set_contract(c, 4);
        for (int i = 0; i < 3; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[3] = 12;
        c->words_mask = 1u << 3;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 3; c->bufs[0] = 0; c->bufs[1] = 1; c->bufs[2] = 2;
        c->nparam = 1; c->param_idx[0] = 3; c->param_words[0] = 3; c->param_off[0] = 0;
        c->shared_bytes = 0;
        return 1;
    }
    if (strcmp(s, "lfm3_rms_add_rms") == 0) {
        // 0=o 1=w1 2=x(rw) 3=w2 4=xn; 5=params (nrows, n_embd, eps_bits).
        bc_set_contract(c, 6);
        for (int i = 0; i < 5; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[5] = 12;
        c->words_mask = 1u << 5;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 5; for (int i = 0; i < 5; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 5; c->param_words[0] = 3; c->param_off[0] = 0;
        c->shared_bytes = 1024;
        return 1;
    }
    if (strcmp(s, "rms_norm") == 0 || strcmp(s, "add_rms_norm") == 0) {
        int add = strcmp(s, "add_rms_norm") == 0;
        bc_set_contract(c, add ? 5 : 4);
        for (int i = 0; i < (add ? 4 : 3); i++) c->arg_bytes[i] = 8;
        c->arg_bytes[add ? 4 : 3] = 12;
        c->words_mask = 1u << (add ? 4 : 3);
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = add ? 4 : 3;
        for (int i = 0; i < (int)c->nbuf; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = add ? 4 : 3; c->param_words[0] = 3; c->param_off[0] = 0;
        c->shared_bytes = 1024;
        return 1;
    }
    if (strcmp(s, "rope_q") == 0 || strcmp(s, "rope_q_split") == 0) {
        bc_set_contract(c, 5);
        for (int i = 0; i < 4; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[4] = 16;
        c->words_mask = 1u << 4;
        c->req_tx = 64; c->max_threads = 64;
        c->nbuf = 4; for (int i = 0; i < 4; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 4; c->param_words[0] = 4; c->param_off[0] = 0;
        c->shared_bytes = 0;
        return 1;
    }
    if (strcmp(s, "lfm3_kv_store_q8") == 0) {
        // 7 buffers (k, v, kc, vc, inv_freq, positions, row_base) + 4-word params.
        bc_set_contract(c, 8);
        for (int i = 0; i < 7; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[7] = 16;
        c->words_mask = 1u << 7;
        c->req_tx = 128; c->max_threads = 128;
        c->nbuf = 7; for (int i = 0; i < 7; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 7; c->param_words[0] = 4; c->param_off[0] = 0;
        c->shared_bytes = 0;
        return 1;
    }
    if (strcmp(s, "kv_store") == 0 || strcmp(s, "kv_store_split") == 0) {
        bc_set_contract(c, 8);
        for (int i = 0; i < 7; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[7] = 16;
        c->words_mask = 1u << 7;
        c->req_tx = 64; c->max_threads = 64;
        c->nbuf = 7; for (int i = 0; i < 7; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 7; c->param_words[0] = 4; c->param_off[0] = 0;
        c->shared_bytes = 0;
        return 1;
    }
    if (strcmp(s, "swiglu") == 0 || strcmp(s, "add") == 0) {
        bc_set_contract(c, 4);
        for (int i = 0; i < 3; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[3] = 12;
        c->words_mask = 1u << 3;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 3; c->bufs[0] = 0; c->bufs[1] = 1; c->bufs[2] = 2;
        c->nparam = 1; c->param_idx[0] = 3; c->param_words[0] = 3; c->param_off[0] = 0;
        c->shared_bytes = 0;
        return 1;
    }
    if (strcmp(s, "argmax") == 0) {
        bc_set_contract(c, 3);
        c->arg_bytes[0] = 8; c->arg_bytes[1] = 8; c->arg_bytes[2] = 12;
        c->words_mask = 1u << 2;
        c->req_tx = 1024; c->max_threads = 1024;
        c->nbuf = 2; c->bufs[0] = 0; c->bufs[1] = 1;
        c->nparam = 1; c->param_idx[0] = 2; c->param_words[0] = 3; c->param_off[0] = 0;
        c->shared_bytes = 8192;
        return 1;
    }
    if (bc_starts(s, "attn_prefix_")) {
        bc_set_contract(c, 6);
        for (int i = 0; i < 5; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[5] = 32;
        c->words_mask = 1u << 5;
        c->req_tx = consts[3]; c->max_threads = consts[3];
        c->nbuf = 5; for (int i = 0; i < 5; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 5; c->param_words[0] = 8; c->param_off[0] = 0;
        c->shared_bytes = 8192 + consts[3] * 16 * 4 + 2048;
        return consts[3] != 0;
    }
    if (strcmp(s, "attn_merge") == 0) {
        bc_set_contract(c, 4);
        for (int i = 0; i < 3; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[3] = 32;
        c->words_mask = 1u << 3;
        c->req_tx = consts[3] / 4; c->max_threads = c->req_tx;
        c->nbuf = 3; c->bufs[0] = 0; c->bufs[1] = 1; c->bufs[2] = 2;
        c->nparam = 1; c->param_idx[0] = 3; c->param_words[0] = 8; c->param_off[0] = 0;
        c->shared_bytes = 0;
        return consts[3] >= 4 && consts[3] % 4 == 0;
    }
    if (bc_starts(s, "attn_tail_")) {
        bc_set_contract(c, 7);
        for (int i = 0; i < 5; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[5] = 32;
        c->arg_bytes[6] = 8;
        c->words_mask = 1u << 5;
        c->req_tx = 128; c->max_threads = 128;
        c->nbuf = 6; c->bufs[0] = 0; c->bufs[1] = 1; c->bufs[2] = 2; c->bufs[3] = 3; c->bufs[4] = 4; c->bufs[5] = 6;
        c->nparam = 1; c->param_idx[0] = 5; c->param_words[0] = 8; c->param_off[0] = 0;
        c->shared_bytes = 8192 + 128 * 16 * 4 + 2048;
        return 1;
    }
    if (bc_starts(s, "attn_prefill_")) {
        bc_set_contract(c, 6);
        for (int i = 0; i < 4; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[4] = 32;
        c->arg_bytes[5] = 4;
        c->words_mask = (1u << 4) | (1u << 5);
        c->req_tx = consts[3]; c->max_threads = consts[3];
        c->nbuf = 4; for (int i = 0; i < 4; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 2;
        c->param_idx[0] = 4; c->param_words[0] = 8; c->param_off[0] = 0;
        c->param_idx[1] = 5; c->param_words[1] = 1; c->param_off[1] = 8;
        c->shared_bytes = 8192 + consts[3] * 16 * 4 + 2048;
        return consts[3] != 0;
    }
    if (strcmp(s, "lfm3_conv") == 0) {
        bc_set_contract(c, 5);
        for (int i = 0; i < 4; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[4] = 16;
        c->words_mask = 1u << 4;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 4; for (int i = 0; i < 4; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 4; c->param_words[0] = 4; c->param_off[0] = 0;
        return 1;
    }
    if (strcmp(s, "lfm3_gate") == 0) {
        bc_set_contract(c, 4);
        for (int i = 0; i < 3; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[3] = 16;
        c->words_mask = 1u << 3;
        c->req_tx = 128; c->max_threads = 128;
        c->nbuf = 3; for (int i = 0; i < 3; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 3; c->param_words[0] = 4; c->param_off[0] = 0;
        return 1;
    }
    if (strcmp(s, "lfm3_attn_q4") == 0 || strcmp(s, "lfm3_attn_q4_q8") == 0) {
        bc_set_contract(c, 5);
        for (int i = 0; i < 4; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[4] = 32;
        c->words_mask = 1u << 4;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 4; for (int i = 0; i < 4; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 4; c->param_words[0] = 8; c->param_off[0] = 0;
        return 1;
    }
    if (strcmp(s, "lfm3_attn") == 0 || strcmp(s, "lfm3_attn_dec") == 0 ||
        strcmp(s, "lfm3_attn_q8") == 0 || strcmp(s, "lfm3_attn_dec_q8") == 0) {
        // Binding 5 carries the per-row positions buffer; the Vulkan kernels read pos
        // (and, for _dec, the split count and compute/merge phase) from the buffer and
        // gl_NumWorkGroups, so a recorded decode step replays unchanged per token.
        // The params slot still carries pos0/splits/phase for the CPU/Metal backends.
        bc_set_contract(c, 6);
        for (int i = 0; i < 4; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[4] = 32;
        c->arg_bytes[5] = 8;
        c->words_mask = 1u << 4;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 5;
        c->bufs[0] = 0; c->bufs[1] = 1; c->bufs[2] = 2; c->bufs[3] = 3; c->bufs[4] = 5;
        c->nparam = 1; c->param_idx[0] = 4; c->param_words[0] = 8; c->param_off[0] = 0;
        return 1;
    }
    if (strcmp(s, "d1_attn") == 0) {
        bc_set_contract(c, 6);
        for (int i = 0; i < 5; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[5] = 32;
        c->words_mask = 1u << 5;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 5; for (int i = 0; i < 5; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 5; c->param_words[0] = 8; c->param_off[0] = 0;
        c->shared_bytes = 4096;
        return 1;
    }
    if (strcmp(s, "d1_logits") == 0) {
        bc_set_contract(c, 5);
        for (int i = 0; i < 4; i++) c->arg_bytes[i] = 8;
        c->arg_bytes[4] = 20;
        c->words_mask = 1u << 4;
        c->req_tx = 256; c->max_threads = 256;
        c->nbuf = 4; for (int i = 0; i < 4; i++) c->bufs[i] = (uint32_t)i;
        c->nparam = 1; c->param_idx[0] = 4; c->param_words[0] = 5; c->param_off[0] = 0;
        c->shared_bytes = 1024;
        return 1;
    }
    return 0;
}

// Pick the embedded shader for a pipeline name. Attention names carry runtime R (and B)
// but are compiled for each head_dim / threadgroup size.
static const bc_shader *bc_select_shader(const char *s, const uint32_t consts[5]) {
    if (bc_starts(s, "attn_prefill_")) {
        if (bc_ends(s, "_d64") && consts[3] == 64) return bc_find_shader("attn_prefill_d64");
        if (bc_ends(s, "_d128") && consts[3] == 128) return bc_find_shader("attn_prefill_d128");
        return NULL;
    }
    if (bc_starts(s, "attn_prefix_")) {
        if (bc_ends(s, "_d64") && consts[3] == 64) return bc_find_shader("attn_prefix_d64");
        if (bc_ends(s, "_d128") && consts[3] == 128) return bc_find_shader("attn_prefix_d128");
        return NULL;
    }
    if (bc_starts(s, "attn_tail_")) {
        if ((bc_ends(s, "_d64") || bc_ends(s, "_d128")) && (consts[3] == 64 || consts[3] == 128))
            return bc_find_shader("attn_tail_t128");
        return NULL;
    }
    if (strcmp(s, "attn_merge") == 0) {
        if (consts[3] == 64) return bc_find_shader("attn_merge_d64");
        if (consts[3] == 128) return bc_find_shader("attn_merge_d128");
        return NULL;
    }
    return bc_find_shader(s);
}

// ---------------------------------------------------------------------------------------------
// Libraries and pipelines

int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("not a device");
    bc_lib *l = calloc(1, sizeof *l);
    if (!l) return bc_fail("out of memory");
    l->kind = BC_LIB;
    l->dev = bc_dev_ref(d);
    atomic_store(&l->refs, 1);
    *out_lib = bc_handle(l);
    return 0;
}

int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    bc_dev *d = bc_get(dev, BC_DEV);
    bc_lib *l = bc_get(lib, BC_LIB);
    if (!d || !l) return bc_fail("pipeline without a device or a library");
    if (l->dev != d) return bc_fail("library belongs to another device");
    char s[128];
    if (name_len >= sizeof s) return bc_fail("kernel name too long");
    memcpy(s, name, name_len);
    s[name_len] = 0;
    if (n_consts > 5) return bc_fail("a kernel takes at most 5 constants");
    uint32_t c_vals[5] = {0};
    if (n_consts) memcpy(c_vals, consts, n_consts * 4);

    bc_contract contract;
    if (!bc_kernel_contract(s, c_vals, &contract)) {
        char msg[160];
        snprintf(msg, sizeof msg, "no Vulkan kernel %s", s);
        return bc_fail(msg);
    }
    const bc_shader *sh = bc_select_shader(s, c_vals);
    if (!sh) {
        char msg[160];
        snprintf(msg, sizeof msg, "no Vulkan kernel %s", s);
        return bc_fail(msg);
    }
    if (contract.max_threads > d->props.limits.maxComputeWorkGroupInvocations) {
        return bc_fail("kernel needs more threads than this Vulkan device allows");
    }
    if (contract.req_tx > d->props.limits.maxComputeWorkGroupSize[0])
        return bc_fail("kernel needs a wider threadgroup than this Vulkan device allows");

    // Descriptor set layout: one storage buffer binding per kernel buffer argument.
    VkDescriptorSetLayoutBinding bind[8];
    for (uint32_t i = 0; i < contract.nbuf; i++) {
        bind[i].binding = contract.bufs[i];
        bind[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bind[i].descriptorCount = 1;
        bind[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bind[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo dsci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = contract.nbuf,
        .pBindings = bind,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkResult r = d->vk.CreateDescriptorSetLayout(d->dev, &dsci, NULL, &dsl);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 23 * 4,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    r = d->vk.CreatePipelineLayout(d->dev, &plci, NULL, &layout);
    if (r != VK_SUCCESS) {
        d->vk.DestroyDescriptorSetLayout(d->dev, dsl, NULL);
        return bc_fail_vk(r, "vkCreatePipelineLayout");
    }
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sh->words * 4,
        .pCode = sh->code,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    r = d->vk.CreateShaderModule(d->dev, &smci, NULL, &mod);
    if (r != VK_SUCCESS) {
        d->vk.DestroyPipelineLayout(d->dev, layout, NULL);
        d->vk.DestroyDescriptorSetLayout(d->dev, dsl, NULL);
        return bc_fail_vk(r, "vkCreateShaderModule");
    }
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
        },
        .layout = layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    r = d->vk.CreateComputePipelines(d->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline);
    d->vk.DestroyShaderModule(d->dev, mod, NULL);
    if (r != VK_SUCCESS) {
        d->vk.DestroyPipelineLayout(d->dev, layout, NULL);
        d->vk.DestroyDescriptorSetLayout(d->dev, dsl, NULL);
        return bc_fail_vk(r, "vkCreateComputePipelines");
    }
    bc_pipe *p = calloc(1, sizeof *p);
    if (!p) {
        d->vk.DestroyPipeline(d->dev, pipeline, NULL);
        d->vk.DestroyPipelineLayout(d->dev, layout, NULL);
        d->vk.DestroyDescriptorSetLayout(d->dev, dsl, NULL);
        return bc_fail("out of memory");
    }
    p->kind = BC_PIPE;
    p->lib = l;
    atomic_fetch_add(&l->refs, 1);
    p->dev = d;
    p->pipeline = pipeline;
    p->layout = layout;
    p->dsl = dsl;
    p->shader = sh;
    snprintf(p->name, sizeof p->name, "%s", s);
    memcpy(p->consts, c_vals, sizeof c_vals);
    p->contract = contract;
    p->max_threads = contract.max_threads;
    p->shared_bytes = contract.shared_bytes;
    *out_pipe = bc_handle(p);
    return 0;
}

uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!p) return 0;
    if (what == 0) return p->max_threads;
    if (what == 1) return p->dev->subgroup_size;
    if (what == 2) return p->shared_bytes;
    return 0;
}

int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev; (void)queue; (void)bufs; (void)n;
    *out_set = 0;
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Command buffers and encoders

static VkDescriptorPool bc_new_ds_pool(bc_dev *d) {
    VkDescriptorPoolSize sz = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 256 * 8,
    };
    VkDescriptorPoolCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 256,
        .poolSizeCount = 1,
        .pPoolSizes = &sz,
    };
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkResult r = d->vk.CreateDescriptorPool(d->dev, &ci, NULL, &pool);
    if (r != VK_SUCCESS) return VK_NULL_HANDLE;
    return pool;
}

static int32_t bc_cb_begin_impl(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc, int persist) {
    bc_queue *q = bc_get(queue, BC_QUEUE);
    if (!q) return bc_fail("not a queue");
    bc_dev *d = q->dev;
    bc_cb *c = calloc(1, sizeof *c);
    bc_enc *e = calloc(1, sizeof *e);
    if (!c || !e) { free(c); free(e); return bc_fail("out of memory"); }
    c->kind = BC_CB;
    c->queue = q;
    c->dev = bc_dev_ref(d);
    c->begun = 0;
    c->submitted = 0;
    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = d->qfam,
    };
    VkResult r = d->vk.CreateCommandPool(d->dev, &pci, NULL, &c->cmd_pool);
    if (r != VK_SUCCESS) { bc_dev_unref(d); free(c); free(e); return bc_fail_vk(r, "vkCreateCommandPool"); }
    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    r = d->vk.AllocateCommandBuffers(d->dev, &cai, &c->cmd);
    if (r != VK_SUCCESS) {
        d->vk.DestroyCommandPool(d->dev, c->cmd_pool, NULL);
        bc_dev_unref(d);
        free(c); free(e);
        return bc_fail_vk(r, "vkAllocateCommandBuffers");
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    r = d->vk.CreateFence(d->dev, &fci, NULL, &c->fence);
    if (r != VK_SUCCESS) {
        d->vk.FreeCommandBuffers(d->dev, c->cmd_pool, 1, &c->cmd);
        d->vk.DestroyCommandPool(d->dev, c->cmd_pool, NULL);
        bc_dev_unref(d);
        free(c); free(e);
        return bc_fail_vk(r, "vkCreateFence");
    }
    VkDescriptorPool pool = bc_new_ds_pool(d);
    if (!pool) {
        d->vk.DestroyFence(d->dev, c->fence, NULL);
        d->vk.FreeCommandBuffers(d->dev, c->cmd_pool, 1, &c->cmd);
        d->vk.DestroyCommandPool(d->dev, c->cmd_pool, NULL);
        bc_dev_unref(d);
        free(c); free(e);
        return bc_fail("vkCreateDescriptorPool failed");
    }
    c->pools = calloc(1, sizeof *c->pools);
    if (!c->pools) {
        d->vk.DestroyDescriptorPool(d->dev, pool, NULL);
        d->vk.DestroyFence(d->dev, c->fence, NULL);
        d->vk.FreeCommandBuffers(d->dev, c->cmd_pool, 1, &c->cmd);
        d->vk.DestroyCommandPool(d->dev, c->cmd_pool, NULL);
        bc_dev_unref(d);
        free(c); free(e);
        return bc_fail("out of memory");
    }
    c->pools->pool = pool;
    c->cur_pool = c->pools;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = persist ? 0 : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    r = d->vk.BeginCommandBuffer(c->cmd, &bi);
    if (r != VK_SUCCESS) {
        d->vk.DestroyDescriptorPool(d->dev, pool, NULL);
        free(c->pools);
        d->vk.DestroyFence(d->dev, c->fence, NULL);
        d->vk.FreeCommandBuffers(d->dev, c->cmd_pool, 1, &c->cmd);
        d->vk.DestroyCommandPool(d->dev, c->cmd_pool, NULL);
        bc_dev_unref(d);
        free(c); free(e);
        return bc_fail_vk(r, "vkBeginCommandBuffer");
    }
    c->begun = 1;
    c->start_ns = bc_now_ns();
    c->begin_ns = c->start_ns;
    if (persist && getenv("BCPP_PROF") && d->ts_valid && d->ts_period > 0.0f) {
        uint32_t cap = 2048;
        VkQueryPoolCreateInfo qci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = cap * 2,
        };
        c->qres = calloc(cap * 2, sizeof(uint64_t));
        c->qlabel = calloc(cap, 64);
        if (c->qres && c->qlabel
            && d->vk.CreateQueryPool(d->dev, &qci, NULL, &c->qpool) == VK_SUCCESS) {
            d->vk.CmdResetQueryPool(c->cmd, c->qpool, 0, cap * 2);
            c->prof = 1;
            c->qcap = cap;
            c->qn = 0;
        }
    }
    e->kind = BC_ENC;
    e->cb = c;
    *out_cb = bc_handle(c);
    *out_enc = bc_handle(e);
    return 0;
}

int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    return bc_cb_begin_impl(queue, out_cb, out_enc, 0);
}

// Persistent command buffers: recorded once (no ONE_TIME_SUBMIT), ended without
// submitting, then replayed per token with bc_cb_replay + bc_cb_wait_keep.
int32_t bc_cb_begin_persist(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    return bc_cb_begin_impl(queue, out_cb, out_enc, 1);
}

int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!e || !p) return bc_fail("bad pipeline binding");
    e->pipe = p;
    e->shared_bytes = 0;
    for (int i = 0; i < BC_SLOTS; i++) e->slots[i].bytes = 0;
    return 0;
}
int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!e || !b || off >= b->len || index >= BC_SLOTS) return bc_fail("bad buffer binding");
    bc_slot *s = &e->slots[index];
    s->bytes = 8;
    s->is_words = 0;
    s->buf = b;
    s->off = off;
    return 0;
}
int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || n == 0 || n > BC_WORDS || index >= BC_SLOTS || !src) return bc_fail("bad params binding");
    bc_slot *s = &e->slots[index];
    s->bytes = (uint32_t)n * 4;
    s->is_words = 1;
    memcpy(s->words, src, n * 4);
    return 0;
}
int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    bc_enc *e = bc_get(enc, BC_ENC);
    return bc_enc_tgm_apply(e ? &e->shared_bytes : NULL, index, bytes);
}

static int32_t bc_record_barrier(bc_cb *c) {
    if (c->last_barrier) return 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    c->dev->vk.CmdPipelineBarrier(c->cmd,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    c->last_barrier = 1;
    return 0;
}

int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || !e->pipe) return bc_fail("dispatch without a pipeline");
    bc_pipe *p = e->pipe;
    bc_cb *c = e->cb;
    bc_dev *d = c->dev;
    const bc_contract *k = &p->contract;
    for (uint32_t i = 0; i < BC_SLOTS; i++) {
        bc_slot *s = &e->slots[i];
        uint32_t want = i < k->n_args ? k->arg_bytes[i] : 0;
        if (s->bytes != want) {
            char msg[128];
            snprintf(msg, sizeof msg, "kernel argument %u has %u bytes bound, want %u", i, s->bytes, want);
            return bc_fail(msg);
        }
        if (i < k->n_args) {
            int want_words = (int)((k->words_mask >> i) & 1u);
            if (s->is_words != want_words) {
                char msg[128];
                snprintf(msg, sizeof msg, "kernel argument %u kind mismatch (want %s)", i, want_words ? "params" : "buffer");
                return bc_fail(msg);
            }
        }
    }
    uint64_t threads = (uint64_t)tx * ty * tz;
    if (threads == 0 || !gx || !gy || !gz) return bc_fail("empty dispatch");
    if (threads > p->max_threads) return bc_fail("too many threads for this kernel");
    if (tx != k->req_tx || ty != k->req_ty || tz != k->req_tz) {
        char msg[128];
        snprintf(msg, sizeof msg, "bad block size (%u,%u,%u), kernel requires (%u,%u,%u)",
                 tx, ty, tz, k->req_tx, k->req_ty, k->req_tz);
        return bc_fail(msg);
    }

    // Descriptor set for this dispatch.
    VkDescriptorSetLayout dsl = p->dsl;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->cur_pool ? c->cur_pool->pool : VK_NULL_HANDLE,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkResult r = VK_ERROR_OUT_OF_POOL_MEMORY;
    if (c->cur_pool) r = d->vk.AllocateDescriptorSets(d->dev, &dsai, &set);
    if (r != VK_SUCCESS) {
        VkDescriptorPool np = bc_new_ds_pool(d);
        if (!np) return bc_fail("vkCreateDescriptorPool failed");
        bc_ds_pool *node = calloc(1, sizeof *node);
        if (!node) {
            d->vk.DestroyDescriptorPool(d->dev, np, NULL);
            return bc_fail("out of memory");
        }
        node->pool = np;
        node->next = c->pools;
        c->pools = node;
        c->cur_pool = node;
        dsai.descriptorPool = np;
        r = d->vk.AllocateDescriptorSets(d->dev, &dsai, &set);
        if (r != VK_SUCCESS) return bc_fail_vk(r, "vkAllocateDescriptorSets");
    }

    uint32_t pc_words[23];
    memset(pc_words, 0, sizeof pc_words);
    memcpy(pc_words, p->consts, 5 * 4);
    // Push params from the expected indices into pc.p.
    for (uint32_t i = 0; i < k->nparam; i++) {
        bc_slot *s = &e->slots[k->param_idx[i]];
        memcpy(pc_words + 5 + k->param_off[i], s->words, k->param_words[i] * 4);
    }

    VkDescriptorBufferInfo infos[8];
    VkWriteDescriptorSet writes[8];
    memset(writes, 0, sizeof writes);
    for (uint32_t i = 0; i < k->nbuf; i++) {
        uint32_t idx = k->bufs[i];
        bc_slot *s = &e->slots[idx];
        bc_buf *b = s->buf;
        uint64_t align = d->min_ssbo_align ? d->min_ssbo_align : 1;
        uint64_t aoff = (s->off / align) * align;
        uint64_t delta = s->off - aoff;
        if (aoff >= b->alloc_len) return bc_fail("bad buffer binding");
        infos[i].buffer = b->vkbuf;
        infos[i].offset = aoff;
        infos[i].range = b->alloc_len - aoff;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = idx;
        writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
        if (idx >= 8) return bc_fail("buffer binding index exceeds push-constant offset table");
        pc_words[15 + idx] = (uint32_t)delta;
    }
    d->vk.UpdateDescriptorSets(d->dev, k->nbuf, writes, 0, NULL);

    bc_record_barrier(c);
    d->vk.CmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    d->vk.CmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, NULL);
    d->vk.CmdPushConstants(c->cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_words, pc_words);
    if (c->prof && c->qn < c->qcap) {
        uint32_t q = c->qn;
        // One bottom-of-pipe timestamp per dispatch (like the closing memory barrier
        // below); dispatch i spans stamps i..i+1. Top-of-pipe stamps are unreliable here.
        // Push constants: pc_words[5..8] are p[0..3] = n_in, n_out, n_rows, row_bytes.
        if (strncmp(p->name, "mul_mm_dec", 10) == 0) {
            snprintf(c->qlabel[q], 64, "%s %ux%u rb%u", p->name, pc_words[5], pc_words[6], pc_words[8]);
        } else {
            snprintf(c->qlabel[q], 64, "%s", p->name);
        }
        d->vk.CmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qpool, q);
        c->qn = q + 1;
    }
    d->vk.CmdDispatch(c->cmd, gx, gy, gz);
    c->last_barrier = 0;
    return 0;
}

int32_t bc_enc_barrier(uint64_t enc) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e) return bc_fail("not an encoder");
    return bc_record_barrier(e->cb);
}

int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    bc_cb *c = bc_get(cb, BC_CB);
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!c || !e) return bc_fail("commit without a command buffer");
    if (e->cb != c) { free(e); return bc_fail("encoder does not belong to this command buffer"); }
    free(e);
    bc_dev *d = c->dev;
    // Make compute writes visible to host reads after the fence.
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    d->vk.CmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    VkResult r = d->vk.EndCommandBuffer(c->cmd);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkEndCommandBuffer");
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd,
    };
    {
        uint64_t now_ns = bc_now_ns();
        if (c->begin_ns && now_ns > c->begin_ns) d->t_enc_ns += now_ns - c->begin_ns;
        c->start_ns = now_ns;
    }
    r = d->vk.QueueSubmit(d->queue, 1, &si, c->fence);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkQueueSubmit");
    c->submitted = 1;
    return 0;
}

int32_t bc_cb_wait(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("wait without a command buffer");
    bc_dev *d = c->dev;
    VkResult r = VK_SUCCESS;
    if (c->submitted) {
        r = d->vk.WaitForFences(d->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    }
    c->end_ns = bc_now_ns();
    if (c->submitted && c->start_ns && c->end_ns > c->start_ns) d->t_gpu_ns += c->end_ns - c->start_ns;
    d->t_cbs += 1;
    if (getenv("BCPP_TIMING") && d->t_cbs % 32 == 0) {
        fprintf(stderr, "BCPP_TIMING cbs=%llu encode_ms=%llu gpu_ms=%llu\n",
                (unsigned long long)d->t_cbs, (unsigned long long)d->t_enc_ns / 1000000ull,
                (unsigned long long)d->t_gpu_ns / 1000000ull);
    }
    if (r != VK_SUCCESS) {
        bc_fail_vk(r, "vkWaitForFences");
    }
    if (t0) *t0 = c->start_ns;
    if (t1) *t1 = c->end_ns > c->start_ns ? c->end_ns : c->start_ns + 1;
    // Destroy the command buffer's Vulkan resources, then the handle itself.
    if (c->submitted && r != VK_SUCCESS) d->vk.DeviceWaitIdle(d->dev);
    bc_cb_free_pools(d, c);
    if (c->fence) d->vk.DestroyFence(d->dev, c->fence, NULL);
    if (c->cmd) d->vk.FreeCommandBuffers(d->dev, c->cmd_pool, 1, &c->cmd);
    if (c->cmd_pool) d->vk.DestroyCommandPool(d->dev, c->cmd_pool, NULL);
    bc_dev_unref(d);
    free(c);
    return r == VK_SUCCESS ? 0 : -1;
}

int32_t bc_cb_end_record(uint64_t cb, uint64_t enc) {
    bc_cb *c = bc_get(cb, BC_CB);
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!c || !e) return bc_fail("end_record without a command buffer");
    if (e->cb != c) { free(e); return bc_fail("encoder does not belong to this command buffer"); }
    free(e);
    bc_dev *d = c->dev;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    if (c->prof && c->qn > 0 && c->qn < c->qcap) {
        d->vk.CmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qpool, c->qn);
    }
    d->vk.CmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    VkResult r = d->vk.EndCommandBuffer(c->cmd);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkEndCommandBuffer");
    uint64_t now_ns = bc_now_ns();
    if (c->begin_ns && now_ns > c->begin_ns) d->t_enc_ns += now_ns - c->begin_ns;
    c->submitted = 0;
    return 0;
}

int32_t bc_cb_replay(uint64_t cb) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c || !c->cmd) return bc_fail("replay without a recorded command buffer");
    bc_dev *d = c->dev;
    VkResult r = d->vk.ResetFences(d->dev, 1, &c->fence);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkResetFences");
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd,
    };
    c->start_ns = bc_now_ns();
    r = d->vk.QueueSubmit(d->queue, 1, &si, c->fence);
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkQueueSubmit");
    c->submitted = 1;
    c->begin_ns = c->start_ns;
    return 0;
}

int32_t bc_cb_wait_keep(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("wait without a command buffer");
    bc_dev *d = c->dev;
    VkResult r = VK_SUCCESS;
    if (c->submitted) {
        r = d->vk.WaitForFences(d->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    }
    c->end_ns = bc_now_ns();
    if (c->submitted && c->start_ns && c->end_ns > c->start_ns) d->t_gpu_ns += c->end_ns - c->start_ns;
    d->t_cbs += 1;
    if (getenv("BCPP_TIMING") && d->t_cbs % 32 == 0) {
        fprintf(stderr, "BCPP_TIMING cbs=%llu encode_ms=%llu gpu_ms=%llu\n",
                (unsigned long long)d->t_cbs, (unsigned long long)d->t_enc_ns / 1000000ull,
                (unsigned long long)d->t_gpu_ns / 1000000ull);
    }
    if (r != VK_SUCCESS) return bc_fail_vk(r, "vkWaitForFences");
    bc_cb_prof_dump(c);
    if (t0) *t0 = c->start_ns;
    if (t1) *t1 = c->end_ns > c->start_ns ? c->end_ns : c->start_ns + 1;
    return 0;
}

int32_t bc_cb_drop(uint64_t cb) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("drop without a command buffer");
    bc_dev *d = c->dev;
    if (c->submitted) d->vk.WaitForFences(d->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    bc_cb_free_pools(d, c);
    if (c->qpool) d->vk.DestroyQueryPool(d->dev, c->qpool, NULL);
    free(c->qres);
    free(c->qlabel);
    if (c->fence) d->vk.DestroyFence(d->dev, c->fence, NULL);
    if (c->cmd) d->vk.FreeCommandBuffers(d->dev, c->cmd_pool, 1, &c->cmd);
    if (c->cmd_pool) d->vk.DestroyCommandPool(d->dev, c->cmd_pool, NULL);
    bc_dev_unref(d);
    free(c);
    return 0;
}

void bc_release(uint64_t h) {
    if (!h) return;
    void *p = (void *)(uintptr_t)h;
    switch (*(uint32_t *)p) {
        case BC_DEV: bc_dev_unref(p); return;
        case BC_QUEUE: {
            bc_queue *q = p;
            bc_dev_unref(q->dev);
            free(q);
            return;
        }
        case BC_BUF: {
            bc_buf *b = p;
            bc_dev *d = b->dev;
            if (b->imported) {
                if (b->vkbuf) d->vk.DestroyBuffer(d->dev, b->vkbuf, NULL);
                if (b->mem) d->vk.FreeMemory(d->dev, b->mem, NULL);
                if (b->host_mmap) munmap(b->host_mmap, b->host_mmap_len);
            } else {
                if (b->map) d->vk.UnmapMemory(d->dev, b->mem);
                if (b->mem) d->vk.FreeMemory(d->dev, b->mem, NULL);
                if (b->vkbuf) d->vk.DestroyBuffer(d->dev, b->vkbuf, NULL);
            }
            atomic_fetch_sub(&d->allocated, b->len);
            bc_dev_unref(d);
            free(b);
            return;
        }
        case BC_LIB: bc_lib_unref(p); return;
        case BC_PIPE: {
            bc_pipe *pp = p;
            bc_dev *d = pp->dev;
            if (pp->pipeline) d->vk.DestroyPipeline(d->dev, pp->pipeline, NULL);
            if (pp->layout) d->vk.DestroyPipelineLayout(d->dev, pp->layout, NULL);
            if (pp->dsl) d->vk.DestroyDescriptorSetLayout(d->dev, pp->dsl, NULL);
            bc_lib_unref(pp->lib);
            free(pp);
            return;
        }
        case BC_CB: {
            bc_cb *c = p;
            bc_dev *d = c->dev;
            if (c->submitted) d->vk.DeviceWaitIdle(d->dev);
            bc_cb_free_pools(d, c);
            if (c->qpool) d->vk.DestroyQueryPool(d->dev, c->qpool, NULL);
            free(c->qres);
            free(c->qlabel);
            if (c->fence) d->vk.DestroyFence(d->dev, c->fence, NULL);
            if (c->cmd) d->vk.FreeCommandBuffers(d->dev, c->cmd_pool, 1, &c->cmd);
            if (c->cmd_pool) d->vk.DestroyCommandPool(d->dev, c->cmd_pool, NULL);
            bc_dev_unref(d);
            free(c);
            return;
        }
        case BC_ENC: {
            bc_enc *e = p;
            free(e);
            return;
        }
        default: return;
    }
}
