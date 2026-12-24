"""MPC planner with AdaJEPA: test-time adaptation of the world model between replans.

Samples are planned one at a time by the inherited MPC loop, each starting from
the pre-adaptation weights (independent adaptation). The adaptation plugs into
the loop via the _post_env_feedback hook: after each replan, the executed
environment segment is added to a replay buffer and the world model is
finetuned on it (see AdaJEPATrainer).
"""

import csv
import json
import os
import re
import time

import numpy as np
import torch

from .adajepa import AdaJEPATrainer
from .drift_detector import DriftDetector
from .mpc import MPCPlanner, _cuda_sync
from utils import move_to_device


class AdaJEPAMPCPlanner(MPCPlanner):
    def __init__(self, adapt=None, **kwargs):
        super().__init__(**kwargs)
        adapt = dict(adapt) if adapt else {}
        self.adajepa_finetune_every = adapt.get("finetune_every", 1)
        self.replay_mode, self.replay_size = self._parse_replay_buffer(adapt.get("replay_buffer", False))
        self.adajepa_trainer = AdaJEPATrainer(
            wm=self.wm,
            lr=adapt.get("lr", 5e-4),
            steps=adapt.get("steps", 1),
            optimizer_name=adapt.get("optimizer", "adam"),
            finetune_encoder=adapt.get("finetune_encoder", True),
            last_layer_only=adapt.get("last_layer_only", True),
            encoder_lr=adapt.get("encoder_lr", None),
            encoder_last_layer_only=adapt.get("encoder_last_layer_only", True),
            restore_p=adapt.get("restore_p", 0.0),
            ema_alpha=adapt.get("ema_alpha", None),
            fisher_lambda=adapt.get("fisher_lambda", 0.0),
            fisher_ema=adapt.get("fisher_ema", 0.9),
        )
        self.select_filter = bool(adapt.get("select_filter", False))
        self.select_quantile = float(adapt.get("select_quantile", 0.8))
        # Continual adaptation: keep adapted weights (and online Fisher/EMA state)
        # across samples so forgetting under a corruption stream is measurable.
        # The replay buffer is still cleared per sample to avoid merging
        # non-contiguous segments from different episodes.
        self.continual_ada = bool(adapt.get("continual_ada", False))
        # Drift detection (①-layer): local-entropy + global-KL, optional.
        self.drift_enabled = bool(adapt.get("drift_enabled", False))
        self.drift_detector = None
        if self.drift_enabled:
            self.drift_detector = DriftDetector(
                window=adapt.get("drift_window", 10),
                kl_high=adapt.get("drift_kl_high", 2.0),
                kl_mid=adapt.get("drift_kl_mid", 1.0),
                ent_high=adapt.get("drift_ent_high", 1.0),
                ent_mid=adapt.get("drift_ent_mid", 0.5),
                ema_gamma=adapt.get("drift_ema_gamma", 0.9),
            )
            self.drift_detector.anchor_source(self._encode_obs_feat(self.evaluator.obs_0))
        # UG-AdaJEPA (②-layer): MC Dropout uncertainty weighting, optional.
        self.ug_enabled = bool(adapt.get("ug_enabled", False))
        self.ug_mc_samples = int(adapt.get("ug_mc_samples", 10))
        self.ug_log_scale = float(adapt.get("ug_log_scale", 1.0))
        self.ug_drop_threshold = float(adapt.get("ug_drop_threshold", 0.05))
        # CUG-AdaJEPA (③-layer): knowledge protection — conditional reset on
        # severe drift ("first-aid" mode). Fisher accumulates across samples via
        # continual_ada; the reset restores params to source when drift is severe.
        self.kp_reset_enabled = bool(adapt.get("kp_reset_enabled", False))
        self.kp_reset_scope = adapt.get("kp_reset_scope", "encoder_head")
        self.kp_reset_fraction = float(adapt.get("kp_reset_fraction", 1.0))
        self.kp_reset_cooldown = int(adapt.get("kp_reset_cooldown", 20))
        self.kp_clear_buffer_on_reset = bool(adapt.get("kp_clear_buffer_on_reset", False))
        self._total_iters = 0
        self._last_reset_iter = -self.kp_reset_cooldown
        self._adajepa_loss_records = []
        self._records = []
        self._sample_idx = 0
        self._obs_buffer, self._act_buffer, self._segment_scores = [], [], []

    @staticmethod
    def _parse_replay_buffer(cfg):
        """false -> keep all segments; 'recent<N>' keeps the last N;
        'hard<N>' keeps the N with the highest prediction loss."""
        if not cfg:
            return None, 0
        m = re.match(r"(recent|hard)(\d+)$", str(cfg))
        if not m:
            raise ValueError(
                f"Invalid adapt.replay_buffer: {cfg!r}; expected false, 'recent<N>', or 'hard<N>'"
            )
        return m.group(1), int(m.group(2))

    def plan(self, obs_0, obs_g, actions=None):
        """Plan one sample at a time. By default the weights reset before each
        sample (independent adaptation); with continual_ada the weights/fisher/EMA
        persist across samples so forgetting under a corruption stream is visible."""
        n_evals = obs_0["visual"].shape[0]
        all_actions, all_action_lens = [], []
        self._records = []

        for i in range(n_evals):
            if not self.continual_ada:
                self.adajepa_trainer.reset()
            self._sample_idx = i
            self._obs_buffer, self._act_buffer, self._segment_scores = [], [], []
            self.plan_suffix = f"_s{i}"
            actions_i, action_len_i = self._plan_single(
                obs_0_i={k: v[i : i + 1] for k, v in obs_0.items()},
                obs_g_i={k: v[i : i + 1] for k, v in obs_g.items()},
                env_i=_EnvWorkerProxy(self.env, i),
                seed_i=[self.evaluator.seed[i]],
                state_0_i=self.evaluator.state_0[i : i + 1],
                state_g_i=self.evaluator.state_g[i : i + 1],
            )
            all_actions.append(actions_i)
            all_action_lens.append(action_len_i)

        self.plan_suffix = ""
        if not self.continual_ada:
            self.adajepa_trainer.reset()
        self._dump_per_iter_logs(self._records, n_evals)
        self._dump_adajepa_loss_csv()

        # Pad per-sample action sequences to a common length before concatenating;
        # action_len keeps the true number of actions per sample.
        max_T = max(a.shape[1] for a in all_actions)
        padded = []
        for a in all_actions:
            if a.shape[1] < max_T:
                pad = torch.zeros(
                    a.shape[0], max_T - a.shape[1], a.shape[2],
                    device=a.device, dtype=a.dtype,
                )
                a = torch.cat([a, pad], dim=1)
            padded.append(a)
        return torch.cat(padded, dim=0), np.concatenate(all_action_lens)

    def _plan_single(self, obs_0_i, obs_g_i, env_i, seed_i, state_0_i, state_g_i):
        """Point the shared evaluator at one sample, run the inherited MPC loop, restore."""
        saved = (
            self.evaluator.env,
            self.evaluator.seed,
            self.evaluator.obs_0,
            self.evaluator.obs_g,
            self.evaluator.state_0,
            self.evaluator.state_g,
        )
        self.evaluator.env = env_i
        self.evaluator.seed = seed_i
        self.evaluator.obs_0 = obs_0_i
        self.evaluator.obs_g = obs_g_i
        self.evaluator.state_0 = state_0_i
        self.evaluator.state_g = state_g_i
        try:
            return super().plan(obs_0_i, obs_g_i)
        finally:
            (
                self.evaluator.env,
                self.evaluator.seed,
                self.evaluator.obs_0,
                self.evaluator.obs_g,
                self.evaluator.state_0,
                self.evaluator.state_g,
            ) = saved

    def _post_env_feedback(self, taken_actions, e_obses):
        """Adapt the world model on the newly executed segment (MPC-loop hook)."""
        obs_seq, act_seq = self._extract_adajepa_data(e_obses, taken_actions, self.iter)
        self._obs_buffer.append(obs_seq)
        self._act_buffer.append(act_seq)
        self._segment_scores = self._trim_buffer(
            self._obs_buffer, self._act_buffer, self._segment_scores
        )

        # Record the corruption stream position *before* advancing, so each log
        # row is tagged with the corruption the model actually saw this iter.
        scheduler = getattr(self.evaluator, "corruption_scheduler", None)
        if scheduler is not None and scheduler.active:
            global_step = scheduler.global_step
            corruption = scheduler.current()[0]
        else:
            global_step = None
            corruption = self.evaluator.ood_corruption

        rec = {
            "sample_idx": self._sample_idx,
            "step": self.iter + 1,
            "global_step": global_step,
            "corruption": corruption,
            "success": bool(self.is_success[0]),
            "t_plan_s": self.t_plan_s,
        }
        extra_logs = None
        if (self.iter + 1) % self.adajepa_finetune_every == 0:
            _cuda_sync()
            t0 = time.perf_counter()
            self._segment_scores, pred_loss, step_losses = self._finetune_with_buffer(
                self._obs_buffer, self._act_buffer, self._segment_scores
            )
            _cuda_sync()
            rec["t_adajepa_s"] = time.perf_counter() - t0
            rec["adajepa/pred_loss"] = pred_loss
            if self.drift_detector is not None:
                z_feat = self._encode_obs_feat(e_obses)
                entropy, kl = self.drift_detector.update(pred_loss, z_feat)
                rec["drift/entropy"] = entropy
                rec["drift/kl"] = kl
                level = self.drift_detector.level()
                rec["drift/level"] = level
                # Knowledge protection: on severe drift (and outside cooldown),
                # restore params to source ("first-aid").
                if (
                    self.kp_reset_enabled
                    and level == "severe"
                    and self._total_iters - self._last_reset_iter >= self.kp_reset_cooldown
                ):
                    self.adajepa_trainer.conditional_reset(
                        scope=self.kp_reset_scope, fraction=self.kp_reset_fraction
                    )
                    self._last_reset_iter = self._total_iters
                    rec["kp/reset"] = True
                    if self.kp_clear_buffer_on_reset:
                        self._obs_buffer, self._act_buffer, self._segment_scores = [], [], []
            self._record_adajepa_losses(self._sample_idx, self.iter + 1, step_losses)
            extra_logs = {"adajepa/pred_loss": pred_loss}
        self._records.append(rec)

        # Advance the corruption stream exactly once per MPC iteration.
        if scheduler is not None and scheduler.active:
            scheduler.advance()
        self._total_iters += 1
        return extra_logs

    def _extract_adajepa_data(self, e_obses, taken_actions, iter_idx: int):
        """Slice this iteration's T*frameskip+1 env frames from the cumulative
        rollout at the model stride: T+1 frames aligned with the T taken actions."""
        fs = self.evaluator.frameskip
        T = taken_actions.shape[1]
        start = iter_idx * T * fs
        obs_chunk = {k: v[:, start : start + T * fs + 1 : fs] for k, v in e_obses.items()}
        return self.preprocessor.transform_obs(obs_chunk), taken_actions.cpu()

    @torch.no_grad()
    def _encode_obs_feat(self, obs):
        """Encode an observation dict to flattened visual embeddings (N, d)."""
        trans_obs = move_to_device(self.preprocessor.transform_obs(obs), self.evaluator.device)
        z_visual = self.wm.encode_obs(trans_obs)["visual"]  # (b, t, p, d)
        return z_visual.reshape(-1, z_visual.shape[-1])

    def _trim_buffer(self, obs_buffer, act_buffer, scores):
        """Prune the replay buffer in place. Returns the updated scores list."""
        if not self.replay_mode or len(obs_buffer) <= self.replay_size:
            return scores
        if self.replay_mode == "recent" or not scores:
            del obs_buffer[: -self.replay_size]
            del act_buffer[: -self.replay_size]
            return scores[-self.replay_size :]
        # hard: keep top-N by previous scores; newest (unscored) segments always kept.
        scores = scores + [float("inf")] * (len(obs_buffer) - len(scores))
        top_idx = sorted(
            sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.replay_size]
        )
        obs_buffer[:] = [obs_buffer[i] for i in top_idx]
        act_buffer[:] = [act_buffer[i] for i in top_idx]
        return [scores[i] for i in top_idx]

    def _finetune_with_buffer(self, obs_buffer, act_buffer, scores):
        """Finetune on the buffer. Returns (updated_scores, final_pred_loss, step_losses)."""
        if self.select_filter and len(obs_buffer) > 1:
            # EATA-style sample selection: drop the highest-loss (most unreliable)
            # segments, keeping only the bottom `select_quantile` fraction. Filtering
            # may break temporal contiguity, so force non-merged finetune.
            sel_scores = self.adajepa_trainer.score_segments(obs_buffer, act_buffer)
            keep_n = max(1, int(len(obs_buffer) * self.select_quantile))
            keep_idx = sorted(
                sorted(range(len(sel_scores)), key=lambda i: sel_scores[i])[:keep_n]
            )
            obs_buffer = [obs_buffer[i] for i in keep_idx]
            act_buffer = [act_buffer[i] for i in keep_idx]
            if scores:
                scores = [scores[i] for i in keep_idx]
        # hard-buffer segments are non-contiguous, so they cannot be merged.
        merge = (self.replay_mode != "hard") and not self.select_filter
        sample_weights = None
        if self.ug_enabled and len(obs_buffer) > 1:
            # UG-AdaJEPA: MC Dropout variance -> weights -> drop low-weight segments.
            variances = self.adajepa_trainer.mc_variances(
                obs_buffer, act_buffer, K=self.ug_mc_samples
            )
            weights = self.adajepa_trainer.variance_to_weights(
                variances, log_scale=self.ug_log_scale
            )
            keep_mask = weights >= self.ug_drop_threshold
            if not keep_mask.any():
                keep_mask = torch.zeros_like(keep_mask, dtype=torch.bool)
                keep_mask[torch.argmax(weights)] = True  # always keep at least one
            keep_idx = [i for i in range(len(obs_buffer)) if keep_mask[i]]
            obs_buffer = [obs_buffer[i] for i in keep_idx]
            act_buffer = [act_buffer[i] for i in keep_idx]
            if scores:
                scores = [scores[i] for i in keep_idx]
            sample_weights = weights[keep_mask]
            merge = False  # weighted loss requires unmerged per-segment segments
        step_losses = self.adajepa_trainer.finetune(
            obs_buffer, act_buffer, merge=merge, sample_weights=sample_weights
        )
        pred_loss = step_losses[-1] if step_losses else 0.0
        if self.replay_mode == "hard":
            scores = self.adajepa_trainer.score_segments(obs_buffer, act_buffer)
        return scores, pred_loss, step_losses

    def _record_adajepa_losses(self, sample_idx, mpc_iter, step_losses):
        for s, loss in enumerate(step_losses):
            self._adajepa_loss_records.append(
                {
                    "sample_idx": int(sample_idx),
                    "mpc_iter": int(mpc_iter),
                    "adajepa_step": int(s + 1),
                    "loss": float(loss),
                }
            )

    def _dump_adajepa_loss_csv(self):
        if not self._adajepa_loss_records or self.log_filename is None:
            return
        path = os.path.join(os.path.dirname(self.log_filename) or ".", "adajepa_losses.csv")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_idx", "mpc_iter", "adajepa_step", "loss"])
            writer.writeheader()
            for rec in self._adajepa_loss_records:
                writer.writerow(rec)

    def _dump_per_iter_logs(self, records, n_evals):
        if self.log_filename is None or not records:
            return
        out_dir = os.path.dirname(self.log_filename) or "."
        with open(os.path.join(out_dir, "per_iter_logs.json"), "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        # Per-step success rate across samples (success carries forward once reached).
        success_step = {}
        for rec in records:
            if rec["success"] and rec["sample_idx"] not in success_step:
                success_step[rec["sample_idx"]] = rec["step"]
        for step in sorted({rec["step"] for rec in records}):
            n_success = sum(
                1 for i in range(n_evals) if success_step.get(i, np.inf) <= step
            )
            self.dump_logs({"mpc/success_rate": n_success / n_evals, "step": step})


class _EnvWorkerProxy:
    """Single-worker view of a SubprocVectorEnv or SerialVectorEnv, exposing the
    vectorized-env API with batch-1 arrays."""

    def __init__(self, parent_env, env_idx: int):
        from env.serial_vector_env import SerialVectorEnv

        if isinstance(parent_env, SerialVectorEnv):
            self._env = parent_env.envs[env_idx]
            self._mode = "serial"
        else:
            self._worker = parent_env.workers[env_idx]
            self._mode = "subproc"

    def rollout(self, seed, init_state, actions):
        if self._mode == "serial":
            obs, state = self._env.rollout(seed[0], init_state[0], actions[0])
        else:
            self._worker.rollout(seed[0], init_state[0], actions[0])
            obs, state = self._worker.recv()
        return {k: v[np.newaxis] for k, v in obs.items()}, state[np.newaxis]

    def eval_state(self, goal_state, cur_state):
        if self._mode == "serial":
            result = self._env.eval_state(goal_state[0], cur_state[0])
        else:
            result = self._worker.eval_state(goal_state[0], cur_state[0])
        return {k: np.expand_dims(np.asarray(v), 0) for k, v in result.items()}

    def prepare(self, seed, init_state):
        if self._mode == "serial":
            obs, state = self._env.prepare(seed[0], init_state[0])
        else:
            obs, state = self._worker.prepare(seed[0], init_state[0])
        return {k: v[np.newaxis] for k, v in obs.items()}, state[np.newaxis]

    def update_env(self, env_info):
        if self._mode == "serial":
            self._env.update_env(env_info[0])
        else:
            self._worker.update_env(env_info[0])
