/* A teacher that expects traffic to move (PLAN_REAL_TRAFFIC.md Section 4).
 *
 * teacher.c prices every action as if traffic stayed at the last step's mean. Here each price
 * is the average over several futures. Each future is a stretch from another moment of the same
 * trace, scaled so that the step before it has the last step's mean. */
#include "teacher.c"

#define MAXFUTURES 16
#define MAXLOOK 60

static double moves_cost(const State *s, const double *futures, int n, int lookahead, const double *hpa,
                         const int *approved, double limit) {
    const double stop = limit * n * (1.0 + 1e-12); /* never drop an action over a rounding error */
    double total[MAXFUTURES], sum = 0;
    for (int m = 0; m < n; m++) {
        total[m] = lookahead_cost(s, futures + (size_t)m * lookahead * SUB, NULL, 0, lookahead, hpa, approved, stop - sum);
        sum += total[m];
        if (sum >= stop) return INFINITY;
    }
    for (int gap = 1; gap < n; gap *= 2) /* in pairs, so that the mean of equal prices is exactly that price */
        for (int m = 0; m + gap < n; m += 2 * gap) total[m] += total[m + gap];
    return total[0] / n;
}

/* ``starts`` (steps x n) holds the first step of every stretch. With ``proposals``, label the states
 * another controller reached, as teach() does. Without, the teacher drives. Returns the cost. */
double moves(const double *trace, int steps, const int32_t *proposals, int lookahead, int n, const int32_t *starts,
             const double *hpa, int32_t *best, double *regret, int32_t *out_approved, int32_t *out_ready,
             double *out_queue) {
    static _Thread_local double futures[MAXFUTURES * MAXLOOK * SUB];
    double means[MAXSTEPS], highest = 0, cost = 0;
    State s;
    state_init(&s);
    memset(best, 0, sizeof(int32_t) * steps * S);
    memset(regret, 0, sizeof(double) * steps * S * 4);
    for (int k = 0; k < steps; k++) {
        double sum = 0;
        for (int t = 0; t < SUB; t++) {
            sum += trace[k * SUB + t];
            if (trace[k * SUB + t] > highest) highest = trace[k * SUB + t];
        }
        means[k] = sum / SUB;
    }
    for (int k = 0; k < steps; k++) {
        int approved[S], proposal[S], choice[S] = {0};
        if (k > 0) {
            for (int m = 0; m < n; m++) {
                int from = starts[k * n + m];
                double before = means[from - 1] > 1.0 ? means[from - 1] : 1.0, scale = means[k - 1] / before;
                for (int i = 0; i < lookahead * SUB; i++) { /* never above the trace's own highest second */
                    double v = trace[from * SUB + i] * scale;
                    futures[m * lookahead * SUB + i] = v < highest ? v : highest;
                }
            }
            double lowest = INFINITY;
            int seen[257][S], n_seen = 0;
            for (int code = -1; code < 256; code++) { /* the HPA rule's own proposal first, as in planner() */
                int repeat = 0;
                if (code < 0) hpa_proposal(&s, hpa, hpa[4], proposal);
                else for (int i = 0; i < S; i++) proposal[i] = (code >> (2 * i) & 3) - 1;
                arbitrate(&s, proposal, approved);
                for (int j = 0; j < n_seen && !repeat; j++) repeat = !memcmp(seen[j], approved, sizeof approved);
                if (repeat) continue;
                memcpy(seen[n_seen++], approved, sizeof approved);
                double total = moves_cost(&s, futures, n, lookahead, hpa, approved, lowest);
                if (total < lowest) lowest = total, memcpy(choice, approved, sizeof choice);
            }
            for (int i = 0; i < S; i++) best[k * S + i] = choice[i];
            for (int i = 0; i < S && proposals; i++)
                for (int j = 0; j < 4; j++) {
                    memcpy(proposal, choice, sizeof proposal);
                    proposal[i] = j - 1;
                    arbitrate(&s, proposal, approved);
                    if (memcmp(approved, choice, sizeof approved))
                        regret[(k * S + i) * 4 + j] =
                            moves_cost(&s, futures, n, lookahead, hpa, approved, INFINITY) - lowest;
                }
        }
        if (proposals) {
            for (int i = 0; i < S; i++) proposal[i] = proposals[k * S + i];
            arbitrate(&s, proposal, approved);
        } else memcpy(approved, choice, sizeof approved);
        cost += advance(&s, trace + k * SUB, approved);
        record(&s, k, approved, out_approved, out_ready, out_queue);
    }
    return cost;
}
