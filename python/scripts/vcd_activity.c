/* Switching activity of a VCD stream, per module instance and per window of clock cycles.
 *
 *   vcd_activity <clock var path> <cycles per window> <output prefix> < dump.vcd
 *
 * Reads a value change dump on stdin (a pipe from the simulator, so the dump is never stored) and writes
 *   <prefix>_scopes.csv   scope,path                     every scope of the dump
 *   <prefix>_toggles.csv  window,scope,toggles           bit toggles (0 <-> 1) of the nets of each scope
 *   <prefix>_we.csv       window,scope,cycles            clock cycles in which a 1-bit net named "we" was 1
 *   <prefix>_state.csv    path,cycle,value               every change of a state register (a net named "st" or "state")
 *   <prefix>_phases.csv   phase,cycles,values            each combination of state register values met (a phase), in the
 *                                                        order of the registers in _state_paths.csv, with its cycles
 *   <prefix>_phase_toggles.csv phase,scope,toggles,we_cycles   toggles and "we" cycles of each scope in each phase
 *   <prefix>_state_paths.csv index,path
 *   <prefix>_summary.csv  key,value                      cycles, windows, ids, total toggles
 * A net seen in several scopes (a port and the wire it is connected to) has one id code; its toggles go to the
 * deepest of those scopes, so a module's ports count in the module.  Transitions from or to x and z are not toggles.
 * Not counted: the clock (its two transitions per cycle are the clock tree's, not the logic's) and the variables of
 * functions and tasks, which are one static copy shared by every call and so change with each call, not with hardware.
 * The changes of one time step are applied together; a step with a rising edge of the clock first samples "we" and the
 * state registers (the values the registers see at that edge), then counts its changes in the cycle that the edge
 * starts and in the phase given by the sampled state values: a register that changes at an edge was set by the state
 * before it.
 * Part of python/scripts/run_hw_activity.py, which compiles it with cc -O2.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXSCOPES 65536
#define HASHSIZE (1u << 20)

typedef struct {
    char *code;
    int width, depth, scope, is_clk, we_scope, state_path;
    char *val;
} Var;

static Var *vars;
static int nvars, capvars;
static int *table; /* hash -> var index + 1 */
static char *scope_path[MAXSCOPES];
static int scope_depth[MAXSCOPES], scope_skip[MAXSCOPES], nscopes;
static char *state_paths[4096];
static int state_var[4096], nstate;
#define MAXPHASES 4096
static char *phase_key[MAXPHASES];
static long long phase_cycles[MAXPHASES], *ptog, *pwe;
static int nphases, cur_phase = -1;
static int phase_index(const char *key) {
    for (int i = 0; i < nphases; i++) if (!strcmp(phase_key[i], key)) return i;
    if (nphases == MAXPHASES) { fprintf(stderr, "too many phases\n"); exit(1); }
    phase_key[nphases] = strdup(key);
    return nphases++;
}

static unsigned hash(const char *s) {
    unsigned h = 2166136261u;
    while (*s) h = (h ^ (unsigned char)*s++) * 16777619u;
    return h;
}
static int find(const char *code) {
    unsigned h = hash(code) & (HASHSIZE - 1);
    while (table[h]) {
        if (!strcmp(vars[table[h] - 1].code, code)) return table[h] - 1;
        h = (h + 1) & (HASHSIZE - 1);
    }
    return -1;
}
static int add(const char *code, int width) {
    if (nvars == capvars) {
        capvars = capvars ? 2 * capvars : 4096;
        vars = realloc(vars, capvars * sizeof(Var));
    }
    Var *v = &vars[nvars];
    v->code = strdup(code);
    v->width = width;
    v->depth = -1;
    v->scope = 0;
    v->is_clk = 0;
    v->we_scope = -1;
    v->state_path = -1;
    v->val = malloc(width + 1);
    memset(v->val, 'x', width);
    v->val[width] = 0;
    unsigned h = hash(code) & (HASHSIZE - 1);
    while (table[h]) h = (h + 1) & (HASHSIZE - 1);
    table[h] = nvars + 1;
    return nvars++;
}

/* per-window accumulators, grown as windows appear */
static long long *tog, *wec; /* [window * nscopes + scope] */
static int nwin_alloc;
static void ensure_window(int w) {
    if (w < nwin_alloc) return;
    int n = nwin_alloc ? nwin_alloc : 64;
    while (n <= w) n *= 2;
    tog = realloc(tog, (size_t)n * nscopes * sizeof(long long));
    wec = realloc(wec, (size_t)n * nscopes * sizeof(long long));
    memset(tog + (size_t)nwin_alloc * nscopes, 0, (size_t)(n - nwin_alloc) * nscopes * sizeof(long long));
    memset(wec + (size_t)nwin_alloc * nscopes, 0, (size_t)(n - nwin_alloc) * nscopes * sizeof(long long));
    nwin_alloc = n;
}

/* the changes of the current time step */
typedef struct { int var; char *val; } Change;
static Change *step;
static int nstep, capstep;

static long long toggles_of(const Var *v, const char *nv, int nlen) {
    /* nv is MSB first and may be shorter than the width: extend with 0, or with x/z if it starts with x/z */
    long long t = 0;
    for (int i = 0; i < v->width; i++) {
        char o = v->val[v->width - 1 - i];
        char n = i < nlen ? nv[nlen - 1 - i] : ((nv[0] == 'x' || nv[0] == 'X') ? 'x' : (nv[0] == 'z' || nv[0] == 'Z') ? 'z' : '0');
        if ((o == '0' || o == '1') && (n == '0' || n == '1') && o != n) t++;
    }
    return t;
}
static void set_value(Var *v, const char *nv, int nlen) {
    for (int i = 0; i < v->width; i++) {
        char n = i < nlen ? nv[nlen - 1 - i] : ((nv[0] == 'x' || nv[0] == 'X') ? 'x' : (nv[0] == 'z' || nv[0] == 'Z') ? 'z' : '0');
        v->val[v->width - 1 - i] = n;
    }
}
static long long value_int(const Var *v) {
    long long x = 0;
    for (int i = 0; i < v->width && i < 62; i++) {
        char c = v->val[v->width - 1 - i];
        if (c == '1') x |= 1ll << i;
        else if (c != '0') return -1;
    }
    return x;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <clock var path> <cycles per window> <output prefix> < dump.vcd\n", argv[0]);
        return 2;
    }
    const char *clk_path = argv[1];
    int W = atoi(argv[2]);
    const char *prefix = argv[3];
    table = calloc(HASHSIZE, sizeof(int));
    static char line[1 << 16], tok[8][4096];
    int stack[512], sp = 0, clk = -1;
    scope_path[0] = strdup("");
    scope_depth[0] = 0;
    nscopes = 1;
    /* ---- header ---- */
    while (fgets(line, sizeof line, stdin)) {
        if (!strncmp(line, "$enddefinitions", 15)) break;
        int n = sscanf(line, "%4095s %4095s %4095s %4095s %4095s %4095s %4095s", tok[0], tok[1], tok[2], tok[3], tok[4], tok[5], tok[6]);
        if (n >= 3 && !strcmp(tok[0], "$scope")) {
            int parent = sp ? stack[sp - 1] : 0;
            char buf[8192];
            snprintf(buf, sizeof buf, "%s%s%s", scope_path[parent], parent ? "." : "", tok[2]);
            scope_path[nscopes] = strdup(buf);
            scope_depth[nscopes] = sp + 1;
            scope_skip[nscopes] = scope_skip[parent] || !strcmp(tok[1], "function") || !strcmp(tok[1], "task");
            stack[sp++] = nscopes++;
        } else if (n >= 1 && !strcmp(tok[0], "$upscope")) {
            sp--;
        } else if (n >= 5 && !strcmp(tok[0], "$var")) {
            int width = atoi(tok[2]);
            if (scope_skip[sp ? stack[sp - 1] : 0]) continue; /* a function's or task's variable: never read */
            int k = find(tok[3]);
            if (k < 0) k = add(tok[3], width);
            Var *v = &vars[k];
            int sc = sp ? stack[sp - 1] : 0;
            if (scope_depth[sc] > v->depth) { v->depth = scope_depth[sc]; v->scope = sc; }
            char full[8192];
            snprintf(full, sizeof full, "%s.%s", scope_path[sc], tok[4]);
            if (!strcmp(full, clk_path)) { v->is_clk = 1; clk = k; }
            if (width == 1 && !strcmp(tok[4], "we")) v->we_scope = sc;
            if ((!strcmp(tok[4], "state") || !strcmp(tok[4], "st")) && v->state_path < 0 && nstate < 4096) {
                v->state_path = nstate; state_var[nstate] = k; state_paths[nstate++] = strdup(full);
            }
        }
    }
    if (clk < 0) { fprintf(stderr, "clock %s not found in the dump\n", clk_path); return 1; }
    ptog = calloc((size_t)MAXPHASES * nscopes, sizeof(long long));
    pwe = calloc((size_t)MAXPHASES * nscopes, sizeof(long long));
    FILE *fs = fopen((snprintf(line, sizeof line, "%s_state.csv", prefix), line), "w");
    fprintf(fs, "path,cycle,value\n");
    long long cycle = -1, total = 0;
    int posedge = 0, maxwin = 0;
    char clkprev = 'x';

    #define FLUSH() do { \
        if (posedge) { \
            cycle++; \
            int w = (int)(cycle / W); ensure_window(w); if (w > maxwin) maxwin = w; \
            char key[8192]; int kl = 0; key[0] = 0; \
            for (int j = 0; j < nstate; j++) kl += snprintf(key + kl, sizeof key - kl, "%s%lld", j ? ":" : "", value_int(&vars[state_var[j]])); \
            cur_phase = phase_index(key); phase_cycles[cur_phase]++; \
            for (int i = 0; i < nvars; i++) { \
                if (vars[i].we_scope >= 0 && vars[i].val[0] == '1') { \
                    wec[(size_t)w * nscopes + vars[i].we_scope]++; pwe[(size_t)cur_phase * nscopes + vars[i].we_scope]++; } \
            } \
        } \
        int w = cycle < 0 ? 0 : (int)(cycle / W); ensure_window(w); \
        for (int s = 0; s < nstep; s++) { \
            Var *v = &vars[step[s].var]; int nl = (int)strlen(step[s].val); \
            long long t = v->is_clk ? 0 : toggles_of(v, step[s].val, nl); \
            tog[(size_t)w * nscopes + v->scope] += t; total += t; \
            if (cur_phase >= 0) ptog[(size_t)cur_phase * nscopes + v->scope] += t; \
            set_value(v, step[s].val, nl); \
            if (v->state_path >= 0) fprintf(fs, "%s,%lld,%lld\n", state_paths[v->state_path], cycle, value_int(v)); \
            free(step[s].val); \
        } \
        nstep = 0; posedge = 0; \
    } while (0)

    while (fgets(line, sizeof line, stdin)) {
        char *p = line;
        size_t L = strlen(p);
        while (L && (p[L - 1] == '\n' || p[L - 1] == '\r')) p[--L] = 0;
        if (!L) continue;
        if (p[0] == '#') { FLUSH(); continue; }
        if (p[0] == '$') continue; /* $dumpvars, $end, $dumpon, ... */
        char *val, *code;
        if (p[0] == 'b' || p[0] == 'B') {
            char *sp2 = strchr(p, ' ');
            if (!sp2) continue;
            *sp2 = 0;
            val = p + 1;
            code = sp2 + 1;
        } else if (p[0] == 'r' || p[0] == 'R' || p[0] == 's' || p[0] == 'S') {
            continue;
        } else {
            static char one[2];
            one[0] = p[0]; one[1] = 0;
            val = one;
            code = p + 1;
        }
        int k = find(code);
        if (k < 0) continue;
        if (k == clk) {
            if (clkprev == '0' && val[0] == '1') posedge = 1;
            clkprev = val[0];
        }
        if (nstep == capstep) { capstep = capstep ? 2 * capstep : 4096; step = realloc(step, capstep * sizeof(Change)); }
        step[nstep].var = k;
        step[nstep].val = strdup(val);
        nstep++;
    }
    FLUSH();
    fclose(fs);

    FILE *f = fopen((snprintf(line, sizeof line, "%s_scopes.csv", prefix), line), "w");
    fprintf(f, "scope,path\n");
    for (int s = 0; s < nscopes; s++) fprintf(f, "%d,%s\n", s, scope_path[s]);
    fclose(f);
    f = fopen((snprintf(line, sizeof line, "%s_toggles.csv", prefix), line), "w");
    fprintf(f, "window,scope,toggles\n");
    for (int w = 0; w <= maxwin; w++)
        for (int s = 0; s < nscopes; s++)
            if (tog[(size_t)w * nscopes + s]) fprintf(f, "%d,%d,%lld\n", w, s, tog[(size_t)w * nscopes + s]);
    fclose(f);
    f = fopen((snprintf(line, sizeof line, "%s_we.csv", prefix), line), "w");
    fprintf(f, "window,scope,cycles\n");
    for (int w = 0; w <= maxwin; w++)
        for (int s = 0; s < nscopes; s++)
            if (wec[(size_t)w * nscopes + s]) fprintf(f, "%d,%d,%lld\n", w, s, wec[(size_t)w * nscopes + s]);
    fclose(f);
    f = fopen((snprintf(line, sizeof line, "%s_state_paths.csv", prefix), line), "w");
    fprintf(f, "index,path\n");
    for (int j = 0; j < nstate; j++) fprintf(f, "%d,%s\n", j, state_paths[j]);
    fclose(f);
    f = fopen((snprintf(line, sizeof line, "%s_phases.csv", prefix), line), "w");
    fprintf(f, "phase,cycles,values\n");
    for (int i = 0; i < nphases; i++) fprintf(f, "%d,%lld,%s\n", i, phase_cycles[i], phase_key[i]);
    fclose(f);
    f = fopen((snprintf(line, sizeof line, "%s_phase_toggles.csv", prefix), line), "w");
    fprintf(f, "phase,scope,toggles,we_cycles\n");
    for (int i = 0; i < nphases; i++)
        for (int s = 0; s < nscopes; s++)
            if (ptog[(size_t)i * nscopes + s] || pwe[(size_t)i * nscopes + s])
                fprintf(f, "%d,%d,%lld,%lld\n", i, s, ptog[(size_t)i * nscopes + s], pwe[(size_t)i * nscopes + s]);
    fclose(f);
    f = fopen((snprintf(line, sizeof line, "%s_summary.csv", prefix), line), "w");
    fprintf(f, "key,value\ncycles,%lld\nwindow_cycles,%d\nwindows,%d\nids,%d\nscopes,%d\ntoggles,%lld\n", cycle + 1, W,
            maxwin + 1, nvars, nscopes, total);
    fclose(f);
    return 0;
}
