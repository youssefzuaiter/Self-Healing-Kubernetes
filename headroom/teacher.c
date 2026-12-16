/* The planner of fast.c, asked about states that another controller reached. */
#include "fast.c"

static double lookahead_cost(const State *s, const double *trace, const double *flat, int k, int last,
                             const double *hpa, const int *approved, double limit) {
    State f = *s;
    double total = advance(&f, flat ? flat : trace + k * SUB, approved);
    for (int j = k + 1; j < last && total < limit; j++) {
        int proposal[S], then[S];
        hpa_proposal(&f, hpa, hpa[4], proposal);
        arbitrate(&f, proposal, then);
        total += advance(&f, flat ? flat : trace + j * SUB, then);
    }
    return total;
}

/* ``proposals``: the raw proposals the other controller sent. At each step before one is
 * applied, find the planner's joint action (``best``, approved deltas) and what each change
 * of one service's proposal would add to its lookahead cost (``regret``, steps x 4 x 4). */
void teach(const double *trace, int steps, const int32_t *proposals, int lookahead, int know_future,
           const double *hpa, int32_t *best, double *regret) {
    State s;
    state_init(&s);
    memset(best, 0, sizeof(int32_t) * steps * S);
    memset(regret, 0, sizeof(double) * steps * S * 4);
    for (int k = 0; k < steps; k++) {
        int approved[S], proposal[S];
        if (k > 0) {
            double mean = 0, flat[SUB], lowest = INFINITY;
            for (int t = 0; t < SUB; t++) mean += trace[(k - 1) * SUB + t] / SUB;
            for (int t = 0; t < SUB; t++) flat[t] = mean;
            const double *assumed = know_future ? NULL : flat;
            int last = know_future && k + lookahead > steps ? steps : k + lookahead;
            int seen[257][S], n_seen = 0, choice[S] = {0};
            for (int code = -1; code < 256; code++) { /* the HPA rule's own proposal first, as in planner() */
                int repeat = 0;
                if (code < 0) hpa_proposal(&s, hpa, hpa[4], proposal);
                else for (int i = 0; i < S; i++) proposal[i] = (code >> (2 * i) & 3) - 1;
                arbitrate(&s, proposal, approved);
                for (int j = 0; j < n_seen && !repeat; j++) repeat = !memcmp(seen[j], approved, sizeof approved);
                if (repeat) continue;
                memcpy(seen[n_seen++], approved, sizeof approved);
                double total = lookahead_cost(&s, trace, assumed, k, last, hpa, approved, lowest);
                if (total < lowest) lowest = total, memcpy(choice, approved, sizeof choice);
            }
            for (int i = 0; i < S; i++) {
                best[k * S + i] = choice[i];
                for (int j = 0; j < 4; j++) {
                    memcpy(proposal, choice, sizeof proposal);
                    proposal[i] = j - 1;
                    arbitrate(&s, proposal, approved);
                    if (memcmp(approved, choice, sizeof approved))
                        regret[(k * S + i) * 4 + j] =
                            lookahead_cost(&s, trace, assumed, k, last, hpa, approved, INFINITY) - lowest;
                }
            }
        }
        for (int i = 0; i < S; i++) proposal[i] = proposals[k * S + i];
        arbitrate(&s, proposal, approved);
        advance(&s, trace + k * SUB, approved);
    }
}
