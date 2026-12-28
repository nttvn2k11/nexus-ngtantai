#include "nx_internal.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static nx_cpu_config g_cfg;
static int g_inited = 0;
static int g_force_avx2 = -1;
static int g_force_neon = -1;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static int nx_detect_avx2(void) {
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#else
    return 0;
#endif
#else
    return 0;
#endif
}

static int nx_detect_neon(void) {
#if defined(__aarch64__)
    return 1;
#else
    return 0;
#endif
}

static int nx_env_int(const char *name, int fallback) {
    const char *v = getenv(name);
    if (v == NULL || *v == '\0') {
        return fallback;
    }
    char *end = NULL;
    const long parsed = strtol(v, &end, 10);
    if (end == v || parsed < 0) {
        return fallback;
    }
    return (int)parsed;
}

static void nx_read_config(void) {
    const int row_tile = nx_env_int("NEXUS_ROW_TILE", 1);
    const int pair_row_tile = nx_env_int("NEXUS_PAIR_ROW_TILE", 1);
    const char *pairs_tile = getenv("NEXUS_PAIRS_TILE");
    const char *q8_gemv = getenv("NEXUS_Q8_GEMV");

    g_cfg.avx2 = (g_force_avx2 >= 0) ? g_force_avx2 : nx_detect_avx2();
    g_cfg.neon = (g_force_neon >= 0) ? g_force_neon : nx_detect_neon();
    if (g_force_neon < 0 && getenv("NEXUS_NO_NEON") != NULL) {
        g_cfg.neon = 0;
    }
    g_cfg.row_tile = (row_tile == 8) ? 8 : ((row_tile == 4) ? 4 : 1);
    g_cfg.pair_row_tile = (pair_row_tile == 8) ? 8 : ((pair_row_tile == 4) ? 4 : 1);
    g_cfg.prefetch_bytes = nx_env_int("NEXUS_PREFETCH", 0);
    g_cfg.pairs_tile = !(pairs_tile != NULL && strcmp(pairs_tile, "0") == 0);
    g_cfg.q8_gemv = !(q8_gemv != NULL && strcmp(q8_gemv, "0") == 0);
}

static void nx_init_once(void) {
    memset(&g_cfg, 0, sizeof g_cfg);
    nx_read_config();
    g_inited = 1;
}

void nx_init(void) {
    pthread_once(&g_once, nx_init_once);
}

void nx_reload_config(void) {
    nx_init();
    nx_read_config();
}

void nx_set_avx2(int on) {
    nx_init();
#if defined(__x86_64__) || defined(__i386__)
    g_force_avx2 = on ? 1 : 0;
#else
    (void)on;
    g_force_avx2 = 0;
#endif
    nx_read_config();
}

void nx_set_neon(int on) {
    nx_init();
#if defined(__aarch64__)
    g_force_neon = on ? 1 : 0;
#else
    (void)on;
    g_force_neon = 0;
#endif
    nx_read_config();
}

const nx_cpu_config *nx_config(void) {
    if (!g_inited) {
        nx_init();
    }
    return &g_cfg;
}

int nx_avx2_ok(void) {
    return nx_config()->avx2;
}

int nx_neon_ok(void) {
    return nx_config()->neon;
}

size_t nx_type_size(int type) {
    switch (type) {
        case NX_TYPE_F32: return 4;
        case NX_TYPE_F16: return 2;
        case NX_TYPE_BF16: return 2;
        case NX_TYPE_Q4_0: return sizeof(nx_block_q4_0);
        case NX_TYPE_Q4_1: return sizeof(nx_block_q4_1);
        case NX_TYPE_Q5_0: return sizeof(nx_block_q5_0);
        case NX_TYPE_Q5_1: return sizeof(nx_block_q5_1);
        case NX_TYPE_Q8_0: return sizeof(nx_block_q8_0);
        case NX_TYPE_Q8_1: return 36;
        case NX_TYPE_Q2_K: return 84;
        case NX_TYPE_Q3_K: return 110;
        case NX_TYPE_Q4_K: return sizeof(nx_block_q4_K);
        case NX_TYPE_Q5_K: return sizeof(nx_block_q5_K);
        case NX_TYPE_Q6_K: return 210;
        case NX_TYPE_Q8_K: return 292;
        case NX_TYPE_Q4_0T: return sizeof(nx_block_q4_0);
        case NX_TYPE_Q8_0T: return sizeof(nx_block_q8_0);
        default: return 0;
    }
}

int nx_type_block(int type) {
    switch (type) {
        case NX_TYPE_F32:
        case NX_TYPE_F16:
        case NX_TYPE_BF16:
            return 1;
        case NX_TYPE_Q4_0:
        case NX_TYPE_Q4_1:
        case NX_TYPE_Q5_0:
        case NX_TYPE_Q5_1:
        case NX_TYPE_Q8_0:
        case NX_TYPE_Q8_1:
        case NX_TYPE_Q4_0T:
        case NX_TYPE_Q8_0T:
            return NX_QK4_0;
        case NX_TYPE_Q2_K:
        case NX_TYPE_Q3_K:
        case NX_TYPE_Q4_K:
        case NX_TYPE_Q5_K:
        case NX_TYPE_Q6_K:
        case NX_TYPE_Q8_K:
            return NX_QK_K;
        default:
            return 0;
    }
}

int nx_type_is_quant(int type) {
    return nx_type_block(type) > 1;
}
