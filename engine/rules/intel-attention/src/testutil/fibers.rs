//! Runs a work group of a host build as fibers.

/// Lanes, subgroup sum and scheduler. Follows `FIBER_C_HEAD`.
pub(super) const FIBER_C: &str = r#"
typedef uint32_t uint;
#define MAX_T 256
#define FIBER_STACK (64 * 1024)
static ucontext_t g_ctx[MAX_T];
// Switches use _setjmp, as swapcontext makes a syscall each.
static jmp_buf g_main_jb;
static jmp_buf g_jb[MAX_T];
static int g_fresh[MAX_T];
static int g_made[MAX_T];
static char g_stacks[MAX_T][FIBER_STACK];
static uint g_wg_size = 256;
static uint g_gid[3] = {0, 0, 0};
static uint g_tid = 0;
static int g_state[MAX_T];
static void (*g_fn)(void) = NULL;

static float g_sg_f[16][16];

static inline uint get_local_id(uint d) { return d == 0u ? g_tid : 0u; }
static inline uint get_group_id(uint d) { return d < 3u ? g_gid[d] : 0u; }
static inline uint get_sub_group_id(void) { return g_tid >> 4u; }
static inline uint get_sub_group_local_id(void) { return g_tid & 15u; }
static inline uint get_sub_group_size(void) { return 16u; }

static void fiber_yield(void) {
    if (!_setjmp(g_jb[g_tid])) _longjmp(g_main_jb, 1);
}
static void yield_sg(void) { g_state[g_tid] = 1; fiber_yield(); }
static void barrier(int flags) { (void)flags; g_state[g_tid] = 2; fiber_yield(); }

static float sub_group_reduce_add_f(float v) {
    uint sg = g_tid >> 4u, l = g_tid & 15u;
    g_sg_f[sg][l] = v;
    yield_sg();
    float s = 0.0f;
    for (uint i = 0u; i < 16u; i++) s += g_sg_f[sg][i];
    yield_sg();
    return s;
}

static void fiber_entry(void) {
    g_fn();
    g_state[g_tid] = 3;
    _longjmp(g_main_jb, 1);
}
// Runs fiber `t` until it yields or finishes.
static void fiber_enter(uint t) {
    g_tid = t;
    if (_setjmp(g_main_jb)) return;
    if (g_fresh[t]) {
        g_fresh[t] = 0;
        setcontext(&g_ctx[t]);
    }
    _longjmp(g_jb[t], 1);
}
static void run_wg(void (*fn)(void), uint wg_size, uint gx, uint gy, uint gz) {
    g_fn = fn; g_wg_size = wg_size;
    g_gid[0] = gx; g_gid[1] = gy; g_gid[2] = gz;
    for (uint t = 0u; t < wg_size; t++) {
        g_state[t] = 0;
        if (!g_made[t]) {
            getcontext(&g_ctx[t]);
            g_made[t] = 1;
        }
        g_ctx[t].uc_stack.ss_sp = g_stacks[t];
        g_ctx[t].uc_stack.ss_size = FIBER_STACK;
        g_ctx[t].uc_link = NULL;
        makecontext(&g_ctx[t], fiber_entry, 0);
        g_fresh[t] = 1;
    }
    for (;;) {
        int progressed = 0;
        for (uint sg = 0u; sg < wg_size / 16u; sg++) {
            for (;;) {
                int sg_ran = 0;
                for (uint l = 0u; l < 16u; l++) {
                    uint t = sg * 16u + l;
                    if (g_state[t] == 0) {
                        sg_ran = 1; progressed = 1;
                        fiber_enter(t);
                    }
                }
                int all_sg_wait = 1;
                for (uint l = 0u; l < 16u; l++) {
                    if (g_state[sg * 16u + l] != 1) { all_sg_wait = 0; break; }
                }
                if (all_sg_wait) {
                    for (uint l = 0u; l < 16u; l++) g_state[sg * 16u + l] = 0;
                    progressed = 1;
                    continue;
                }
                if (!sg_ran) break;
            }
        }
        int all_done = 1, all_wg_wait = 1;
        for (uint t = 0u; t < wg_size; t++) {
            if (g_state[t] != 3) all_done = 0;
            if (g_state[t] != 2) all_wg_wait = 0;
        }
        if (all_done) break;
        if (all_wg_wait) {
            for (uint t = 0u; t < wg_size; t++) g_state[t] = 0;
            continue;
        }
        if (!progressed) {
            fprintf(stderr, "DEADLOCK in WG (%u,%u,%u)\n", gx, gy, gz);
            exit(3);
        }
    }
}
"#;
