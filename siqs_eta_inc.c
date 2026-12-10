/* Collection ETA, using the same work model as tools/journal-info.py. */

enum { SIQS_ETA_PACE_CAPACITY = 64, SIQS_ETA_WORK_CAPACITY = 256 };

typedef struct {
  uint64_t originals;
  uint32_t full;
} siqs_eta_counts_t;

typedef struct {
  double at;
  siqs_eta_counts_t counts;
} siqs_eta_pace_t;

typedef struct {
  double sampled_at;
  siqs_eta_pace_t pace[SIQS_ETA_PACE_CAPACITY];
  siqs_eta_counts_t work[SIQS_ETA_WORK_CAPACITY];
  size_t pace_count, work_count;
  uint32_t target;
  double blend_start;
  double handoff_excess;
} siqs_eta_state_t;

/* Originals per target relation at the first observed bit size, then
 * change per bit. These are the policy fits in journal-info.py. */
static const struct {
  const char *name;
  unsigned mode, first, last, observed_first;
  double ratio, slope;
} siqs_eta_history[] = {
  { "one_lp_q9_upper_ramp", 1, 198, 218, 199, 4.065466, .003325 },
  { "one_lp_k48_q10_geometry_ramp", 1, 219, 236, 219, 4.818518, -.000514 },
  { "one_lp_k72_q10_fb_taper", 1, 237, 245, 237, 5.312713, .020002 },
  { "two_lp_q11_geometry_ramp", 2, 246, 269, 246, 11.414950, .002278 },
  { "two_lp_mid_fb_release", 2, 270, 299, 270, 11.387969, .079184 },
  { "two_lp_q12_safety_bridge", 2, 300, 310, 300, 13.220305, .080932 },
  { "two_lp_high_q12_interval_rise", 2, 311, 330, 311, 14.112688, .030825 },
  { "two_lp_high_q12_interval_bridge", 2, 331, 360, 331, 14.816474, .081381 },
  { "two_lp_high_q12_interval_finish", 2, 361, 400, 363, 17.468219, .05090753 },
  { "3lp_mid_fb_release", 3, 270, 299, 270, 12.447577, .082646 },
  { "3lp_q12_safety_bridge", 3, 300, 310, 300, 15.565211, .101868 },
  { "3lp_high_q12_interval_rise", 3, 311, 330, 311, 17.851609, .041218 },
  { "3lp_high_q12_interval_bridge", 3, 331, 360, 331, 19.520300, .076022 },
  { "3lp_high_q12_interval_finish", 3, 361, 400, 361, 23.436704, .060158 },
  { "3lp_q12_high_level", 3, 401, 430, 430, 27.161420, .047243 },
  { "3lp_q13_vhigh", 3, 431, 512, 463, 28.382285, .036996 },
};

static double siqs_eta_history_ratio(unsigned mode, unsigned bits,
                                     const char *policy, unsigned first,
                                     unsigned last) {
  size_t i;
  if (!policy || bits < first || bits > last) return -1.;
  /* Use the same fits for the new crossover and for saved older bands. */
  if (mode == 3 && first == 401 && last == 423 &&
      strcmp(policy, "3lp_q12_high_level") == 0)
    last = 430;
  if (mode == 3 && first == 424 && last == 512 &&
      strcmp(policy, "3lp_q13_vhigh") == 0)
    first = 431;
  for (i = 0; i < sizeof(siqs_eta_history) / sizeof(siqs_eta_history[0]); i++) {
    if (siqs_eta_history[i].mode == mode && siqs_eta_history[i].first == first &&
        siqs_eta_history[i].last == last &&
        strcmp(siqs_eta_history[i].name, policy) == 0)
      return siqs_eta_history[i].ratio + siqs_eta_history[i].slope *
             ((double)bits - siqs_eta_history[i].observed_first);
  }
  return -1.;
}

static double siqs_eta_blend_at(unsigned mode) {
  return mode == 2 ? .40 : .45;
}

static void siqs_eta_reset(siqs_eta_state_t *state, double now,
                           uint64_t originals, uint32_t full, uint32_t target,
                           unsigned mode) {
  siqs_eta_counts_t counts = { originals, full };
  state->sampled_at = now;
  state->pace[0].at = now;
  state->pace[0].counts = state->work[0] = counts;
  state->pace_count = state->work_count = 1;
  state->target = target;
  state->blend_start = 0.;
  state->handoff_excess = -1.;
  /* A resumed round can be partway through the normal blend range already.
   * Keep that progress, while using only fresh pace and yield samples. */
  if ((mode == 2 || mode == 3) && target &&
      (double)full / target >= siqs_eta_blend_at(mode)) {
    state->blend_start = siqs_eta_blend_at(mode);
    state->handoff_excess = (double)originals - full;
  }
}

static int siqs_eta_work_supported(const siqs_eta_counts_t *points, size_t n) {
  uint64_t originals;
  if (n < 3) return 0;
  originals = points[n - 1].originals;
  return points[n - 2].originals > originals - originals / 5;
}

static void siqs_eta_sample(siqs_eta_state_t *state, double now,
                            uint64_t originals, uint32_t full, uint32_t target,
                            unsigned mode) {
  siqs_eta_counts_t counts = { originals, full };
  const siqs_eta_counts_t *previous = &state->pace[state->pace_count - 1].counts;
  size_t n;
  if (now < state->sampled_at || originals < previous->originals || full < previous->full)
    siqs_eta_reset(state, now, originals, full, target, mode);
  if (state->target != target) {
    if (state->target) state->pace_count = 0;
    state->target = target;
    state->blend_start = 0.;
    state->handoff_excess = -1.;
  }
  if (!state->pace_count || now > state->sampled_at) {
    if (state->pace_count == SIQS_ETA_PACE_CAPACITY) {
      state->pace_count--;
      memmove(state->pace, state->pace + 1, state->pace_count * sizeof(state->pace[0]));
    }
    state->pace_count++;
  }
  state->sampled_at = now;
  state->pace[state->pace_count - 1].at = now;
  state->pace[state->pace_count - 1].counts = counts;

  if ((mode != 2 && mode != 3) || !target) return;
  n = state->work_count;
  if (originals == state->work[n - 1].originals) {
    state->work[n - 1] = counts;
  } else {
    if (n == SIQS_ETA_WORK_CAPACITY) {
      /* Coarsen the oldest half and retain the recent sample intervals. */
      size_t i, half = n / 2;
      for (i = 0; i < half / 2; i++) state->work[i] = state->work[2 * i];
      memmove(state->work + i, state->work + half, half * sizeof(state->work[0]));
      n -= i;
    }
    state->work[n++] = counts;
    state->work_count = n;
  }
  if (state->blend_start == 0. && siqs_eta_work_supported(state->work, n) &&
      full > state->work[n - 3].full)
    state->blend_start = fmax(siqs_eta_blend_at(mode), (double)full / target);
  if (state->handoff_excess < 0. && state->blend_start > 0. &&
      (double)full / target >= state->blend_start)
    state->handoff_excess = (double)originals - full;
}

static double siqs_eta_recent_work(const siqs_eta_counts_t *points, size_t n,
                                   uint32_t target) {
  uint64_t originals, cutoff;
  size_t first, i;
  double needed, total, mean_x = 0., mean_y, variance = 0., covariance = 0.;
  double slope, rate, cap, before_cap;
  first = n - 1;
  originals = points[first].originals;
  cutoff = originals - originals / 5;
  while (first > 0 && points[first].originals > cutoff) first--;
  needed = target > points[n - 1].full ? target - points[n - 1].full : 0.;
  total = (double)(originals - points[first].originals);
  mean_y = (points[n - 1].full - points[first].full) / total;
  for (i = first + 1; i < n; i++) {
    double dx = (double)(points[i].originals - points[i - 1].originals);
    double midpoint = -.5 * ((double)(originals - points[i].originals) +
                             (double)(originals - points[i - 1].originals));
    mean_x += dx * midpoint;
  }
  mean_x /= total;
  for (i = first + 1; i < n; i++) {
    double dx = (double)(points[i].originals - points[i - 1].originals);
    double midpoint = -.5 * ((double)(originals - points[i].originals) +
                             (double)(originals - points[i - 1].originals));
    double x = midpoint - mean_x;
    variance += dx * x * x;
    covariance += x * (points[i].full - points[i - 1].full - dx * mean_y);
  }
  slope = variance > 0. ? fmax(0., covariance / variance) : 0.;
  rate = fmin(1., mean_y - slope * mean_x);
  if (rate <= 0.) return -1.;
  if (slope == 0.) return needed / rate;
  /* Integrate the growing marginal yield up to the ceiling of one. */
  cap = (1. - rate) / slope;
  before_cap = cap * (rate + 1.) * .5;
  if (needed > before_cap) return cap + needed - before_cap;
  return 2. * needed / (rate + sqrt(rate * rate + 2. * slope * needed));
}

static double siqs_eta_duplicate_work(uint64_t originals, uint32_t full,
                                      uint64_t single, double needed) {
  unsigned i;
  double repeat_fraction, lower, upper, scaled, scale, unseen;
  if (!full || single > full || full > originals) return -1.;
  if (full == originals) return needed;
  if (full == single) return needed * originals / single;
  repeat_fraction = (double)(full - single) / (originals - single);
  if (repeat_fraction == 1.) return needed;

  /* Fit the count of repeat labels, then integrate the resulting yield. */
  lower = 0.;
  upper = 1. / (1. - repeat_fraction);
  for (i = 0; i < 40; i++) {
    double middle = (lower + upper) * .5;
    if (1. + expm1(-middle) / middle < repeat_fraction) lower = middle;
    else upper = middle;
  }
  scaled = (lower + upper) * .5;
  scale = originals / scaled;
  unseen = (1. - (double)single / originals) * exp(-scaled);
  lower = 0.;
  upper = needed / (1. - unseen);
  for (i = 0; i < 40; i++) {
    double middle = (lower + upper) * .5;
    if (middle + unseen * scale * expm1(-middle / scale) < needed) lower = middle;
    else upper = middle;
  }
  return (lower + upper) * .5;
}

static double siqs_eta_remaining(const siqs_eta_state_t *state, unsigned mode,
                                 unsigned bits, const char *policy,
                                 unsigned policy_first, unsigned policy_last,
                                 int use_history, uint64_t single,
                                 uint32_t target) {
  const siqs_eta_pace_t *last = &state->pace[state->pace_count - 1], *first;
  uint64_t originals = last->counts.originals;
  uint32_t full = last->counts.full;
  double needed, duration, rate, ratio = -1., historical = -1., live = -1., weight = 0.;
  double blend_at = siqs_eta_blend_at(mode), handoff_excess = -1.;
  if (!target) return -1.;
  if (full >= target) return 0.;
  if (state->pace_count < 2) return -1.;
  needed = target - full;

  first = state->pace;
  while (first < last - 1 && first->at < last->at - 300.) first++;
  duration = last->at - first->at;
  if (duration <= 0.) return -1.;
  if (mode < 1 || mode > 3) {
    return full > first->counts.full ? needed * duration / (full - first->counts.full) : -1.;
  }
  rate = (originals - first->counts.originals) / duration;
  if (rate <= 0.) return -1.;
  if (use_history) ratio = siqs_eta_history_ratio(mode, bits, policy, policy_first, policy_last);
  if (mode == 1) {
    live = siqs_eta_duplicate_work(originals, full, single, needed);
    weight = live >= 0.;
  } else if (state->target == target) {
    double progress = (double)full / target;
    int supported = siqs_eta_work_supported(state->work, state->work_count);
    handoff_excess = state->handoff_excess;
    if (supported) live = siqs_eta_recent_work(state->work, state->work_count, target);
    /* Pause the handoff during a drought or when the live fit loses support. */
    if (live < 0. && progress >= blend_at &&
        (supported || (state->blend_start > 0. && progress > state->blend_start))) return -1.;
    if (live >= 0. && state->blend_start > 0.) {
      double width = mode == 2 ? .35 : .20;
      weight = fmin(1., fmax(0., (progress - state->blend_start) / width));
    }
  }
  /* An exhausted prior can finish an existing blend only if it was still
   * viable at handoff. The non-completing originals are cumulative. */
  if (ratio > 0. && handoff_excess <= (ratio - 1.) * target) {
    double work = ratio * target - originals;
    /* Keep the blend continuous after the historical budget runs out. */
    if (work >= needed || (live >= 0. && handoff_excess >= 0.))
      historical = fmax(needed, work);
  }
  if (live < 0.) return historical >= 0. ? historical / rate : -1.;
  if (historical < 0.) {
    if (use_history && mode != 1 && full < target * blend_at) return -1.;
    return live / rate;
  }
  return (historical + weight * (live - historical)) / rate;
}
