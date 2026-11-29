"""
Evaluation metrics reported in the paper.

TestWorker creates an EpisodeTracker per episode, calls update() once per decision step
after the team has moved, and stores finalize() in perf_metrics['paper_metrics'];
test_driver.py passes the list of those dicts to summary_lines().

Definitions
  travel dist            mean over agents of each agent's travel distance (m)
  dist to X merged       mean agent travel distance when the merged map first reaches X
  dist to X individual   an agent's own travel distance when its own map first reaches X
                         (pooled over agents and episodes)
  budget violation       some agent travelled more than the budget -> the episode is a
                         failure and the worker ends it at that step
  success                merged map reached 0.99 and no budget violation
  not returned           some agent ended farther than one node from its start
  overlap until X        of the area the team's FoVs swept from the start until the merged
                         map first reached X (0.90 / 0.99), the share swept by >= 2 robots.
                         An episode that never reaches X uses all its steps.
  overlap (episode)      the same over the whole episode
  overlap (step)         per decision step, |cells seen by >= 2 robots| / |cells seen by
                         >= 1 robot|, averaged over the episode's steps

Overlap footprint of a pose: the free cells a robot can see, rays every 0.5 deg across the
FoV out to the sensor range on the ground-truth map, each ray stopping at the first
non-free cell. Ground truth is used rather than any robot's belief, so the value depends
only on the robots' poses and the map.
"""
import numpy as np

FREE_CELL = 255
RAY_ANGLE_INC_DEG = 0.5      # as in the sensor model
RAY_SAMPLE_CELLS = 0.5       # sample each ray every half cell
_EPS = 1e-6


# ---- overlap ---------------------------------------------------------------------------

def _sweep_angles(heading_deg, fov_deg):
    start = (heading_deg - fov_deg / 2.0) % 360.0
    end = (heading_deg + fov_deg / 2.0) % 360.0
    if fov_deg >= 360.0:
        return np.radians(np.arange(0.0, 360.0, RAY_ANGLE_INC_DEG))
    if start < end:
        angles = np.arange(start, end + RAY_ANGLE_INC_DEG, RAY_ANGLE_INC_DEG)
    else:
        angles = np.concatenate([np.arange(start, 360.0, RAY_ANGLE_INC_DEG),
                                 np.arange(0.0, end + RAY_ANGLE_INC_DEG, RAY_ANGLE_INC_DEG)])
    return np.radians(angles % 360.0)


class FootprintCache:
    """Footprints (flat cell indices) of poses on one map, memoised per pose."""

    def __init__(self, ground_truth, origin, sensor_range_m, fov_deg, cell_size):
        self.gt = ground_truth
        self.h, self.w = ground_truth.shape
        self.origin = np.asarray(origin, dtype=float)
        self.cell_size = float(cell_size)
        self.range_cells = float(sensor_range_m) / self.cell_size
        self.fov = float(fov_deg)
        self.samples = np.arange(0.0, self.range_cells, RAY_SAMPLE_CELLS)
        self._cache = {}

    def to_cell(self, position_m):
        return np.round((np.asarray(position_m, dtype=float) - self.origin) / self.cell_size).astype(int)

    def footprint(self, position_m, heading_deg):
        cx, cy = self.to_cell(position_m)
        key = (int(cx), int(cy), round(float(heading_deg) % 360.0, 3))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        rad = _sweep_angles(float(heading_deg), self.fov)
        xs = np.rint(cx + np.outer(np.cos(rad), self.samples)).astype(int)
        ys = np.rint(cy + np.outer(np.sin(rad), self.samples)).astype(int)
        inside = (xs >= 0) & (xs < self.w) & (ys >= 0) & (ys < self.h)
        free = np.zeros(xs.shape, dtype=bool)
        free[inside] = self.gt[ys[inside], xs[inside]] == FREE_CELL
        # a ray sees every sample before its first non-free (or off-map) sample
        visible = np.cumsum(~free, axis=1) == 0
        cells = np.unique(ys[visible] * self.w + xs[visible])
        self._cache[key] = cells
        return cells

    def overlap(self, positions_m, headings_deg):
        prints = [self.footprint(p, h) for p, h in zip(positions_m, headings_deg)]
        if not prints:
            return 0.0
        counts = np.bincount(np.concatenate(prints), minlength=0)
        seen = np.count_nonzero(counts)
        return float(np.count_nonzero(counts >= 2) / seen) if seen else 0.0


def episode_overlap_from_cache(cache, positions_m, headings_deg):
    """Episode overlap for poses (T, N, 2) / (T, N) on an existing FootprintCache."""
    positions_m = np.asarray(positions_m, dtype=float)
    headings_deg = np.asarray(headings_deg, dtype=float)
    if positions_m.size == 0:
        return 0.0
    swept = []
    for robot in range(positions_m.shape[1]):
        cells = [cache.footprint(positions_m[t, robot], headings_deg[t, robot])
                 for t in range(positions_m.shape[0])]
        swept.append(np.unique(np.concatenate(cells)) if cells else np.empty(0, dtype=int))
    counts = np.bincount(np.concatenate(swept))
    seen = np.count_nonzero(counts)
    return float(np.count_nonzero(counts >= 2) / seen) if seen else 0.0


# ---- per-episode tracker ---------------------------------------------------------------

class EpisodeTracker:
    def __init__(self, n_agents, start_locations_m, budget_m, home_tol_m,
                 ground_truth, origin, sensor_range_m, fov_deg, cell_size):
        self.n_agents = n_agents
        self.pose_positions = []   # per step: (N, 2) metres
        self.pose_headings = []    # per step: (N,) degrees
        self.pose_merged = []      # per step: merged explored rate
        self.budget_m = float(budget_m)
        self.home_tol_m = float(home_tol_m)
        self.start = np.asarray(start_locations_m, dtype=float).reshape(-1, 2).copy()
        self.ground_truth = ground_truth
        self.origin = origin
        self.sensor_range_m = sensor_range_m
        self.fov_deg = fov_deg
        self.cell_size = cell_size
        self.dist_to_90 = None
        self.dist_to_99 = None
        self.ind_dist_to_90 = [None] * n_agents
        self.ind_dist_to_99 = [None] * n_agents
        self.violated = False

    def update(self, travel_dists, merged_rate, individual_rates, positions_m=None,
               headings_deg=None):
        """Record one step. Returns True once the budget has been violated."""
        if positions_m is not None and headings_deg is not None:
            self.pose_positions.append(np.asarray(positions_m, dtype=float).reshape(-1, 2).copy())
            self.pose_headings.append(np.asarray(headings_deg, dtype=float).reshape(-1).copy())
            self.pose_merged.append(float(merged_rate))
        travel = np.asarray(travel_dists, dtype=float)
        if self.dist_to_90 is None and merged_rate >= 0.90:
            self.dist_to_90 = float(travel.mean())
        if self.dist_to_99 is None and merged_rate >= 0.99:
            self.dist_to_99 = float(travel.mean())
        for i, rate in enumerate(individual_rates):
            if self.ind_dist_to_90[i] is None and rate >= 0.90:
                self.ind_dist_to_90[i] = float(travel[i])
            if self.ind_dist_to_99[i] is None and rate >= 0.99:
                self.ind_dist_to_99[i] = float(travel[i])
        if np.any(travel > self.budget_m + _EPS):
            self.violated = True
        return self.violated

    def _overlap(self):
        if not self.pose_positions:
            return {}
        cache = FootprintCache(self.ground_truth, self.origin, self.sensor_range_m,
                               self.fov_deg, self.cell_size)
        positions, headings = np.stack(self.pose_positions), np.stack(self.pose_headings)
        merged = np.asarray(self.pose_merged, dtype=float)
        series = [cache.overlap(p, h) for p, h in zip(positions, headings)]
        values = {
            'overlap_episode': episode_overlap_from_cache(cache, positions, headings),
            'overlap_ratio': float(np.mean(series)) if series else None,
        }
        for threshold, key in ((0.90, 'overlap_until_0_90'), (0.99, 'overlap_until_0_99')):
            hit = np.flatnonzero(merged >= threshold)
            k = int(hit[0]) + 1 if hit.size else len(positions)
            values[key] = episode_overlap_from_cache(cache, positions[:k], headings[:k])
        return values

    def finalize(self, travel_dists, merged_rate, individual_rates, final_locations_m):
        self.update(travel_dists, merged_rate, individual_rates)
        travel = np.asarray(travel_dists, dtype=float)
        final = np.asarray(final_locations_m, dtype=float).reshape(-1, 2)
        dist_home = np.linalg.norm(final - self.start, axis=1)
        overlap_values = self._overlap()
        return {
            'overlap_until_0_90': overlap_values.get('overlap_until_0_90'),
            'overlap_until_0_99': overlap_values.get('overlap_until_0_99'),
            'overlap_episode': overlap_values.get('overlap_episode'),
            'overlap_ratio': overlap_values.get('overlap_ratio'),
            'reached_0_90': self.dist_to_90 is not None,
            'travel_dist': float(travel.mean()),
            'agent_travel_dists': travel.tolist(),
            'explored_rate': float(merged_rate),
            'individual_explored_rates': [float(r) for r in individual_rates],
            'reached_0_99': self.dist_to_99 is not None,
            'budget_violated': bool(self.violated),
            'success': (self.dist_to_99 is not None) and not self.violated,
            'not_returned': bool(np.any(dist_home > self.home_tol_m + _EPS)),
            'dist_to_0_90': self.dist_to_90,
            'dist_to_0_99': self.dist_to_99,
            'ind_dist_to_0_90': self.ind_dist_to_90,
            'ind_dist_to_0_99': self.ind_dist_to_99,
        }


# ---- summary over episodes -------------------------------------------------------------

def _mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return 'N/A', 'N/A'
    return float(np.mean(vals)), float(np.std(vals))


def summary_lines(episodes, budget_m, return_safety_margin):
    """'Paper <metric>: value' lines for the evaluation record."""
    n = len(episodes)
    travel = _mean_std([e['travel_dist'] for e in episodes])
    explored = _mean_std([e['explored_rate'] for e in episodes])
    d90 = _mean_std([e['dist_to_0_90'] for e in episodes])
    d99 = _mean_std([e['dist_to_0_99'] for e in episodes])
    ind = _mean_std([r for e in episodes for r in e['individual_explored_rates']])
    ind90 = _mean_std([d for e in episodes for d in e['ind_dist_to_0_90']])
    ind99 = _mean_std([d for e in episodes for d in e['ind_dist_to_0_99']])
    overlap = _mean_std([e.get('overlap_ratio') for e in episodes])
    overlap_episode = _mean_std([e.get('overlap_episode') for e in episodes])
    overlap_90 = _mean_std([e.get('overlap_until_0_90') for e in episodes])
    overlap_99 = _mean_std([e.get('overlap_until_0_99') for e in episodes])
    rate = (lambda key: float(np.mean([e[key] for e in episodes])) if n else 'N/A')
    return [
        f"Paper episodes: {n}",
        f"Paper budget (m): {budget_m}",
        f"Paper return safety margin: {return_safety_margin}",
        f"Paper travel dist mean: {travel[0]}",
        f"Paper travel dist std: {travel[1]}",
        f"Paper explored rate mean: {explored[0]}",
        f"Paper explored rate std: {explored[1]}",
        f"Paper success rate: {rate('success')}",
        f"Paper reached 0.90 rate: {rate('reached_0_90')}",
        f"Paper reached 0.99 rate: {rate('reached_0_99')}",
        f"Paper budget violation rate: {rate('budget_violated')}",
        f"Paper not returned rate: {rate('not_returned')}",
        f"Paper max agent travel (m): {max((max(e['agent_travel_dists']) for e in episodes), default='N/A')}",
        f"Paper overlap until 0.90 mean: {overlap_90[0]}",
        f"Paper overlap until 0.90 std: {overlap_90[1]}",
        f"Paper overlap until 0.99 mean: {overlap_99[0]}",
        f"Paper overlap until 0.99 std: {overlap_99[1]}",
        f"Paper overlap ratio (episode) mean: {overlap_episode[0]}",
        f"Paper overlap ratio (episode) std: {overlap_episode[1]}",
        f"Paper overlap ratio (step) mean: {overlap[0]}",
        f"Paper overlap ratio (step) std: {overlap[1]}",
        f"Paper dist to 0.90 merged mean: {d90[0]}",
        f"Paper dist to 0.90 merged std: {d90[1]}",
        f"Paper dist to 0.99 merged mean: {d99[0]}",
        f"Paper dist to 0.99 merged std: {d99[1]}",
        f"Paper individual explored rate mean: {ind[0]}",
        f"Paper individual explored rate std: {ind[1]}",
        f"Paper dist to 0.90 individual mean: {ind90[0]}",
        f"Paper dist to 0.90 individual std: {ind90[1]}",
        f"Paper dist to 0.99 individual mean: {ind99[0]}",
        f"Paper dist to 0.99 individual std: {ind99[1]}",
    ]
