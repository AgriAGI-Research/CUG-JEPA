"""Deterministic corruption stream scheduler for continual-shift evaluation.

Instead of a single static OOD corruption, this drives a *stream* of corruption
types that switch every `switch_interval` MPC iterations. The stream is keyed by
a global step counter that accumulates across samples, so the whole eval run is
one long continual sequence (the schedule survives per-sample planner resets).

The schedule is a pure function of `global_step`, so the mapping
``global_step -> (corruption, level, seed)`` is fully reproducible: the seed for
stochastic corruptions (snp) is ``base_seed + global_step`` instead of system
entropy, which makes salt-and-pepper noise identical across re-runs.

Layout (for `stream=[a,b,c,d]`, `switch_interval=S`, `cycle=C`, `clean_tail=K`):

    [a...a][b...b][c...c][d...d]  ... (repeated C times) ...  [clean...clean]  [clean...]
    |--S--|--S--|--S--|--S--|                                |-----K-----|   (stays clean)

`cycle=None` disables the clean tail and loops the stream forever.
"""


class CorruptionScheduler:
    def __init__(
        self,
        stream=None,
        switch_interval=100,
        cycle=1,
        clean_tail=0,
        base_seed=0,
        levels=None,
    ):
        # cfg_to_dict collapses hydra lists into comma-joined strings, so accept
        # either a list or "a,b,c" (with optional surrounding brackets).
        if stream is None:
            stream = []
        elif isinstance(stream, str):
            s = stream.strip()
            if s.startswith("[") and s.endswith("]"):
                s = s[1:-1]
            stream = [x for x in s.split(",") if x]
        self.stream = list(stream)
        self.switch_interval = int(switch_interval)
        self.cycle = cycle  # int (number of stream cycles) or None (loop forever)
        self.clean_tail = int(clean_tail)
        self.base_seed = int(base_seed)
        self.levels = dict(levels) if levels else {}
        self.global_step = 0
        self.force_clean = False  # final-eval override: ignore stream, evaluate clean

    @property
    def active(self):
        """True when a corruption stream is configured."""
        return bool(self.stream)

    def _seed(self):
        return self.base_seed + self.global_step

    def _total_flow(self):
        return self.cycle * len(self.stream) * self.switch_interval

    def current(self):
        """Return (corruption_name, level, seed) for the current global step.

        corruption_name is None for the clean source domain. level is None to use
        the corruption's default level (see image_corruption.CORRUPTIONS).
        """
        if self.force_clean or not self.stream:
            return None, None, self._seed()

        step = self.global_step
        if self.cycle is not None and self.cycle >= 1:
            total_flow = self._total_flow()
            if step >= total_flow:
                # Past the stream (either in the clean tail or after it): clean.
                return None, None, self._seed()

        idx = (step // self.switch_interval) % len(self.stream)
        name = self.stream[idx]
        level = self.levels.get(name, None) if self.levels else None
        return name, level, self._seed()

    def advance(self):
        """Step the schedule forward by one MPC iteration."""
        self.global_step += 1
