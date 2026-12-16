/* A fast copy of the frozen simulator (sim/env.py, sim/shield.py) at its default config,
 * plus a known-future search and a short-horizon planner.
 *
 * The frozen simulator stays the authority. check_headroom.py holds this copy to it, and
 * run.py replays every reported result through it.
 *
 * Section numbers refer to docs/SPEC_01_SIMULATOR.md. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define N 5      /* services; node 4 is the Database */
#define S 4      /* scalable services */
#define SUB 5    /* one-second substeps per control step */
#define AGES 5
#define BOOT 4   /* control steps from scale-up to ready: 20 s */
#define QUOTA 28
#define RMAX 10
#define COOLDOWN 6
#define MAXSTEPS 360

static const double MU[N] = {100, 120, 80, 50, 300};
static const double QMAX[N] = {2000, 2000, 1500, 1000, 3000};
static const double BASE[N] = {5, 8, 15, 25, 10};
static const double KAPPA[N] = {0.0, 1.0, 1.5, 2.5, 0.0};

typedef struct {
    double q[N][AGES];
    double down[N], retry[N];
    int32_t ready[N], boot[S][BOOT], cool[S], unused;
    /* What the rules observe. Not part of the physics, so kept last and not compared. */
    double util[S], press[S];
} State;

#define PHYSICS offsetof(State, util)

static void state_init(State *s) {
    memset(s, 0, sizeof *s);
    for (int i = 0; i < S; i++) s->ready[i] = 2;
    s->ready[4] = 1;
}

static int pending(const State *s, int i) {
    return s->boot[i][0] + s->boot[i][1] + s->boot[i][2] + s->boot[i][3];
}

static int clip(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Sections 26-29. Pods terminated in one step are gone before the next decision, so
 * occupancy here is ready + pending. */
static void arbitrate(const State *s, const int *proposal, int *approved) {
    int desired[S], occupancy = s->ready[4], wanted[S];
    for (int i = 0; i < S; i++) {
        desired[i] = s->ready[i] + pending(s, i);
        occupancy += desired[i];
        approved[i] = 0;
        wanted[i] = proposal[i] > 0 ? proposal[i] : 0;
    }
    for (int i = 0; i < S; i++) {
        if (proposal[i] >= 0 || s->cool[i] > 0) continue;
        int allowed = -proposal[i] < desired[i] - 1 ? -proposal[i] : desired[i] - 1;
        if (allowed > 0) approved[i] = -allowed; /* pending is 0 when cooldown is 0 */
    }
    int free_pods = QUOTA - occupancy, any = 1;
    while (free_pods > 0 && any) {
        any = 0;
        for (int i = 0; i < S; i++)
            if (free_pods > 0 && wanted[i] > 0 && desired[i] + approved[i] < RMAX) {
                approved[i]++, wanted[i]--, free_pods--, any = 1;
            }
    }
}

/* One control step (Sections 9 to 31). ``rate`` holds SUB traffic values. Returns J. */
static double advance(State *s, const double *rate, const int *approved) {
    int terminated = 0, moved = 0, occupancy = 0;
    for (int i = 0; i < S; i++) {
        if (approved[i] < 0) s->ready[i] += approved[i], terminated -= approved[i], moved -= approved[i];
        if (approved[i] > 0) s->boot[i][BOOT - 1] += approved[i], s->cool[i] = COOLDOWN, moved += approved[i];
        occupancy += s->ready[i] + pending(s, i);
    }
    occupancy += s->ready[4] + terminated;

    double slo = 0, failure = 0, done[N] = {0}, offered[N] = {0}, left[N];
    for (int t = 0; t < SUB; t++) {
        double start[N], completed[N], timeout[N], ratio[N], latency[N];
        for (int i = 0; i < N; i++) {
            start[i] = 0;
            for (int a = 0; a < AGES; a++) start[i] += s->q[i][a];
        }
        double excess = start[4] / QMAX[4] - 0.5;
        if (excess < 0) excess = 0;
        for (int i = 0; i < N; i++) {
            double capacity = s->ready[i] * MU[i] * (1.0 / (1.0 + KAPPA[i] * excess));
            double arrivals = (s->down[i] + (i == 0 ? rate[t] : 0.0)) + s->retry[i];
            double room = QMAX[i] - start[i];
            if (room < 0) room = 0;
            double accepted = arrivals < room ? arrivals : room, overflow = arrivals - accepted;
            s->q[i][0] += accepted;
            double served[AGES], remaining = capacity, aged = 0;
            for (int a = AGES - 1; a >= 0; a--) {
                served[a] = s->q[i][a] < remaining ? s->q[i][a] : remaining;
                remaining -= served[a];
            }
            completed[i] = 0;
            for (int a = 0; a < AGES; a++) completed[i] += served[a], aged += served[a] * a;
            timeout[i] = s->q[i][AGES - 1] - served[AGES - 1];
            left[i] = 0;
            for (int a = AGES - 1; a > 0; a--) s->q[i][a] = s->q[i][a - 1] - served[a - 1];
            s->q[i][0] = 0;
            for (int a = 0; a < AGES; a++) left[i] += s->q[i][a];

            double failed = overflow + timeout[i], resolved = completed[i] + failed;
            ratio[i] = 1.0 - failed / (resolved > 1.0 ? resolved : 1.0);
            double waited = completed[i] > 0 ? 1000.0 * (aged / completed[i]) : 0.0;
            double backlog = left[i] / (capacity > 1.0 ? capacity : 1.0);
            backlog = 1000.0 * (backlog < 5.0 ? backlog : 5.0);
            latency[i] = BASE[i] + (waited > backlog ? waited : backlog);
            done[i] += completed[i], offered[i] += capacity;
        }
        for (int i = 0; i < N; i++) s->retry[i] = 0.5 * timeout[i];
        s->down[0] = 0;
        s->down[1] = completed[0] * 1.0;
        s->down[2] = completed[0] * 0.8;
        s->down[3] = completed[0] * 0.2;
        s->down[4] = completed[1] * 0.3 + completed[2] * 0.5 + completed[3] * 1.0;

        double p4 = ratio[4], p4_03 = 1.0, p4_05 = 1.0;
        if (p4 != 1.0) p4_03 = pow(p4, 0.3), p4_05 = pow(p4, 0.5);
        failure += 1.0 - ratio[0] * ratio[1] * p4_03 * (0.8 * ratio[2] * p4_05 + 0.2 * ratio[3] * p4);
        double e2e = latency[0] + latency[1] + 0.3 * latency[4] + 0.8 * (latency[2] + 0.5 * latency[4])
                     + 0.2 * (latency[3] + latency[4]);
        double over = (e2e - 250.0) / 250.0;
        slo += over < 0 ? 0 : (over > 5.0 ? 5.0 : over);
    }
    for (int i = 0; i < S; i++) {
        if (approved[i] <= 0 && s->cool[i] > 0) s->cool[i]--;
        s->ready[i] += s->boot[i][0];
        for (int b = 0; b < BOOT - 1; b++) s->boot[i][b] = s->boot[i][b + 1];
        s->boot[i][BOOT - 1] = 0;
        double u = offered[i] > 0 ? done[i] / offered[i] : (done[i] > 0 ? 1.0 : 0.0);
        s->util[i] = u > 1.0 ? 1.0 : u;
        s->press[i] = left[i] / QMAX[i] > 1.0 ? 1.0 : left[i] / QMAX[i];
    }
    return 2.0 * (slo / SUB) + 5.0 * (failure / SUB) + 0.5 * ((double)occupancy / QUOTA) + 0.2 * (moved / 8.0);
}

/* ------------------------------------------------------------------ the simple rules */
static void hpa_proposal(const State *s, const double *target, double tolerance, int *out) {
    for (int i = 0; i < S; i++) {
        int desired = s->ready[i] + pending(s, i);
        double ratio = s->util[i] / target[i];
        out[i] = 0;
        if (fabs(ratio - 1.0) <= tolerance) continue;
        int raw = (int)ceil(desired * ratio);
        out[i] = clip((raw < 1 ? 1 : raw) - desired, -1, 2);
    }
}

/* kind 0: hold. 1: HPA, params = 4 targets, tolerance. 2: threshold rule, params =
 * util_high, util_med, util_low, queue_high, queue_med. 3: +1 everywhere (CONST-QUOTA). */
static void rule_proposal(int kind, const double *p, const State *s, int *out) {
    if (kind == 1) { hpa_proposal(s, p, p[4], out); return; }
    for (int i = 0; i < S; i++) {
        double u = s->util[i], q = s->press[i];
        if (kind == 2) out[i] = (u > p[0] || q > p[3]) ? 2 : (u > p[1] || q > p[4]) ? 1 : (u < p[2] && q == 0.0) ? -1 : 0;
        else out[i] = kind == 3 ? 1 : 0;
    }
}

static void record(const State *s, int k, const int *approved, int32_t *out_approved, int32_t *out_ready,
                   double *out_queue) {
    for (int i = 0; i < S; i++) out_approved[k * S + i] = approved[i];
    for (int i = 0; i < N; i++) {
        out_ready[k * N + i] = s->ready[i];
        out_queue[k * N + i] = 0;
        for (int a = 0; a < AGES; a++) out_queue[k * N + i] += s->q[i][a];
    }
}

double run_rule(const double *trace, int steps, int kind, const double *params, int32_t *out_approved,
                int32_t *out_ready, double *out_queue) {
    State s;
    double cost = 0;
    state_init(&s);
    for (int k = 0; k < steps; k++) {
        int proposal[S] = {0}, approved[S];
        if (k > 0) rule_proposal(kind, params, &s, proposal);
        arbitrate(&s, proposal, approved);
        cost += advance(&s, trace + k * SUB, approved);
        record(&s, k, approved, out_approved, out_ready, out_queue);
    }
    return cost;
}

/* mode 0: rows are raw proposals. mode 1: rows are desired pod counts to move towards. */
double run_rows(const double *trace, int steps, int mode, const int32_t *rows, int32_t *out_approved,
                int32_t *out_ready, double *out_queue) {
    State s;
    double cost = 0;
    state_init(&s);
    for (int k = 0; k < steps; k++) {
        int proposal[S], approved[S];
        for (int i = 0; i < S; i++)
            proposal[i] = clip(rows[k * S + i] - (mode ? s.ready[i] + pending(&s, i) : 0), -1, 2);
        if (mode && k == 0) memset(proposal, 0, sizeof proposal);
        arbitrate(&s, proposal, approved);
        cost += advance(&s, trace + k * SUB, approved);
        record(&s, k, approved, out_approved, out_ready, out_queue);
    }
    return cost;
}

/* ------------------------------------------------------- search with the future known */
typedef struct { uint64_t x; } Rng;
static uint64_t next_u64(Rng *r) { /* splitmix64 */
    uint64_t z = (r->x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double uniform(Rng *r) { return (next_u64(r) >> 11) * 0x1.0p-53; }
static int below(Rng *r, int n) { return (int)(uniform(r) * n); }

/* Simulated annealing over a schedule of desired pod counts. Every schedule goes through
 * the shield, and any approved trajectory is some schedule, so nothing feasible is cut off.
 * Temperatures are fractions of the starting cost. Returns the best cost. */
double search(const double *trace, int steps, const int32_t *init, int free_mask, int64_t iterations, double t0,
              double t1, uint64_t seed, int32_t *best, int64_t *accepted_out) {
    static _Thread_local State at[MAXSTEPS + 1], trial[MAXSTEPS + 1];
    static _Thread_local double cum[MAXSTEPS + 1], trial_cum[MAXSTEPS + 1];
    static _Thread_local int32_t cur[MAXSTEPS * S], cand[MAXSTEPS * S];
    Rng rng = {seed * 0x5851F42D4C957F2DULL + 0x14057B7EF767814FULL};
    int nodes[S], n_nodes = 0;
    for (int i = 0; i < S; i++) if (free_mask >> i & 1) nodes[n_nodes++] = i;
    const double floor_step = 0.5 * 5.0 / QUOTA; /* one pod per service, no other cost */
    size_t bytes = sizeof(int32_t) * steps * S;
    memcpy(cur, init, bytes);
    memcpy(cand, init, bytes);
    memcpy(best, init, bytes);

    int64_t accepted = 0;
    state_init(&at[0]);
    cum[0] = 0;
    for (int k = 0; k < steps; k++) {
        int proposal[S] = {0}, approved[S];
        at[k + 1] = at[k];
        for (int i = 0; i < S && k > 0; i++)
            proposal[i] = clip(cur[k * S + i] - at[k].ready[i] - pending(&at[k], i), -1, 2);
        arbitrate(&at[k], proposal, approved);
        cum[k + 1] = cum[k] + advance(&at[k + 1], trace + k * SUB, approved);
    }
    double start = cum[steps], lowest = start;

    for (int64_t it = 0; it < iterations; it++) {
        double temperature = start * t0 * pow(t1 / t0, (double)it / iterations);
        /* Propose: change one or more services on one interval [a, b). */
        int length = (int)exp(uniform(&rng) * log((double)steps)), a = 1 + below(&rng, steps - 1);
        if (length < 1) length = 1;
        int b = a + length > steps ? steps : a + length;
        double kind = uniform(&rng);
        int chosen = 0;
        if (kind < 0.25 && n_nodes > 1) {
            while (!chosen) for (int j = 0; j < n_nodes; j++) if (next_u64(&rng) >> 63) chosen |= 1 << nodes[j];
        } else chosen = 1 << nodes[below(&rng, n_nodes)];
        double move = uniform(&rng);
        int sign = next_u64(&rng) >> 63 ? 1 : -1, size = move < 0.5 ? 1 : 2 + below(&rng, 2);
        int level = 1 + below(&rng, RMAX), shift = sign * (1 + below(&rng, 6));
        int changed = 0;
        for (int i = 0; i < S; i++) {
            if (!(chosen >> i & 1)) continue;
            for (int k = a; k < b; k++) {
                int old = cur[k * S + i], now;
                if (move < 0.6) now = clip(old + sign * size, 1, RMAX);
                else if (move < 0.8) now = cur[clip(k + shift, 1, steps - 1) * S + i];
                else now = level;
                cand[k * S + i] = now;
                changed |= now != old;
            }
        }
        int end = a, take = 0;
        double total = 0;
        if (changed) {
            double limit = cum[steps] - temperature * log(1.0 - uniform(&rng));
            trial[a] = at[a];
            trial_cum[a] = cum[a];
            take = 1;
            for (int k = a; k < steps; k++) {
                int proposal[S], approved[S];
                for (int i = 0; i < S; i++)
                    proposal[i] = clip(cand[k * S + i] - trial[k].ready[i] - pending(&trial[k], i), -1, 2);
                arbitrate(&trial[k], proposal, approved);
                trial[k + 1] = trial[k];
                trial_cum[k + 1] = trial_cum[k] + advance(&trial[k + 1], trace + k * SUB, approved);
                end = k + 1;
                if (trial_cum[k + 1] + (steps - k - 1) * floor_step > limit) { take = 0; break; }
                if (k + 1 >= b && memcmp(&trial[k + 1], &at[k + 1], PHYSICS) == 0) break; /* futures merge */
            }
            total = trial_cum[end] + (cum[steps] - cum[end]);
            if (total > limit) take = 0;
        }
        if (take) {
            double offset = trial_cum[end] - cum[end];
            for (int k = a + 1; k <= end; k++) at[k] = trial[k], cum[k] = trial_cum[k];
            for (int k = end + 1; k <= steps; k++) cum[k] += offset;
            memcpy(cur + a * S, cand + a * S, sizeof(int32_t) * (b - a) * S);
            accepted++;
            if (cum[steps] < lowest - 1e-9) lowest = cum[steps], memcpy(best, cur, bytes);
        } else memcpy(cand + a * S, cur + a * S, sizeof(int32_t) * (b - a) * S);
    }
    *accepted_out = accepted;
    return lowest;
}

/* ------------------------------------------------------------------ short-horizon planner
 * At each step, try every joint proposal, then follow the HPA rule for the rest of the
 * lookahead, and take the cheapest. know_future 0: assume traffic stays at the last
 * interval's mean, so the planner is causal. know_future 1: use the true trace. */
double planner(const double *trace, int steps, int lookahead, int know_future, const double *hpa,
               int32_t *out_approved, int32_t *out_ready, double *out_queue) {
    State s;
    double cost = 0;
    state_init(&s);
    for (int k = 0; k < steps; k++) {
        int choice[S] = {0}, seen[256][S], n_seen = 0;
        if (k > 0) {
            double flat[SUB], mean = 0, lowest = INFINITY;
            for (int t = 0; t < SUB; t++) mean += trace[(k - 1) * SUB + t] / SUB;
            for (int t = 0; t < SUB; t++) flat[t] = mean;
            int last = know_future && k + lookahead > steps ? steps : k + lookahead;
            for (int code = -1; code < 256; code++) { /* -1: the HPA rule's own proposal first */
                int proposal[S], approved[S], repeat = 0;
                if (code < 0) hpa_proposal(&s, hpa, hpa[4], proposal);
                else for (int i = 0; i < S; i++) proposal[i] = (code >> (2 * i) & 3) - 1;
                arbitrate(&s, proposal, approved);
                for (int j = 0; j < n_seen && !repeat; j++) repeat = !memcmp(seen[j], approved, sizeof approved);
                if (repeat) continue;
                memcpy(seen[n_seen++], approved, sizeof approved);
                State f = s;
                double total = advance(&f, know_future ? trace + k * SUB : flat, approved);
                for (int j = k + 1; j < last && total < lowest; j++) {
                    int then[S];
                    hpa_proposal(&f, hpa, hpa[4], proposal);
                    arbitrate(&f, proposal, then);
                    total += advance(&f, know_future ? trace + j * SUB : flat, then);
                }
                if (total < lowest) lowest = total, memcpy(choice, approved, sizeof choice);
            }
        }
        cost += advance(&s, trace + k * SUB, choice);
        record(&s, k, choice, out_approved, out_ready, out_queue);
    }
    return cost;
}
