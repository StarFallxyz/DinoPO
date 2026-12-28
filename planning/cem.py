import torch
import numpy as np
from einops import rearrange, repeat
from .base_planner import BasePlanner
from utils import move_to_device


class CEMPlanner(BasePlanner):
    def __init__(
        self,
        horizon,
        topk,
        num_samples,
        var_scale,
        opt_steps,
        eval_every,
        wm,
        action_dim,
        objective_fn,
        preprocessor,
        evaluator,
        wandb_run,
        logging_prefix="plan_0",
        log_filename="logs.json",
        use_precomputed_obs=True,
        batch_evals=True,
        eval_batch_size=2,
        **kwargs,
    ):
        super().__init__(
            wm,
            action_dim,
            objective_fn,
            preprocessor,
            evaluator,
            wandb_run,
            log_filename,
        )
        self.horizon = horizon
        self.topk = topk
        self.num_samples = num_samples
        self.var_scale = var_scale
        self.opt_steps = opt_steps
        self.eval_every = eval_every
        self.use_precomputed_obs = use_precomputed_obs
        self.batch_evals = batch_evals
        self.eval_batch_size = eval_batch_size
        self.logging_prefix = logging_prefix

    def init_mu_sigma(self, obs_0, actions=None):
        """
        actions: (B, T, action_dim) torch.Tensor, T <= self.horizon
        mu, sigma could depend on current obs, but obs_0 is only used for providing n_evals for now
        """
        n_evals = obs_0["visual"].shape[0]
        sigma = self.var_scale * torch.ones([n_evals, self.horizon, self.action_dim])
        if actions is None:
            mu = torch.zeros(n_evals, 0, self.action_dim)
        else:
            mu = actions
        device = mu.device
        t = mu.shape[1]
        remaining_t = self.horizon - t

        if remaining_t > 0:
            new_mu = torch.zeros(n_evals, remaining_t, self.action_dim)
            mu = torch.cat([mu, new_mu.to(device)], dim=1)
        return mu, sigma

    def plan(self, obs_0, obs_g, actions=None):
        """
        Args:
            actions: normalized
        Returns:
            actions: (B, T, action_dim) torch.Tensor, T <= self.horizon
        """
        trans_obs_0 = move_to_device(
            self.preprocessor.transform_obs(obs_0), self.device
        )
        trans_obs_g = move_to_device(
            self.preprocessor.transform_obs(obs_g), self.device
        )
        z_obs_g = self.wm.encode_obs(trans_obs_g)

        mu, sigma = self.init_mu_sigma(obs_0, actions)
        mu, sigma = mu.to(self.device), sigma.to(self.device)
        n_evals = mu.shape[0]

        if self.batch_evals:
            return self._plan_batched(trans_obs_0, z_obs_g, mu, sigma)

        z_obs_0 = self.wm.encode_obs(trans_obs_0) if self.use_precomputed_obs else None
        for i in range(self.opt_steps):
            # optimize individual instances
            losses = []
            for traj in range(n_evals):
                if self.use_precomputed_obs:
                    cur_z_obs_0 = {
                        key: arr[traj : traj + 1].expand(
                            self.num_samples, *arr.shape[1:]
                        )
                        for key, arr in z_obs_0.items()
                    }
                    cur_z_obs_g = {
                        key: arr[traj : traj + 1].expand(
                            self.num_samples, *arr.shape[1:]
                        )
                        for key, arr in z_obs_g.items()
                    }
                else:
                    cur_trans_obs_0 = {
                        key: repeat(
                            arr[traj].unsqueeze(0),
                            "1 ... -> n ...",
                            n=self.num_samples,
                        )
                        for key, arr in trans_obs_0.items()
                    }
                    cur_z_obs_g = {
                        key: repeat(
                            arr[traj].unsqueeze(0),
                            "1 ... -> n ...",
                            n=self.num_samples,
                        )
                        for key, arr in z_obs_g.items()
                    }
                action = (
                    torch.randn(self.num_samples, self.horizon, self.action_dim).to(
                        self.device
                    )
                    * sigma[traj]
                    + mu[traj]
                )
                action[0] = mu[traj]  # optional: make the first one mu itself
                with torch.no_grad():
                    if self.use_precomputed_obs:
                        i_z_obses, i_zs = self.wm.rollout_from_obs_emb(
                            z_obs_0=cur_z_obs_0,
                            act=action,
                        )
                    else:
                        i_z_obses, i_zs = self.wm.rollout(
                            obs_0=cur_trans_obs_0,
                            act=action,
                        )

                loss = self.objective_fn(i_z_obses, cur_z_obs_g)
                topk_idx = torch.argsort(loss)[: self.topk]
                topk_action = action[topk_idx]
                losses.append(loss[topk_idx[0]].item())
                mu[traj] = topk_action.mean(dim=0)
                sigma[traj] = topk_action.std(dim=0)

            self.wandb_run.log(
                {f"{self.logging_prefix}/loss": np.mean(losses), "step": i + 1}
            )
            if self.evaluator is not None and i % self.eval_every == 0:
                logs, successes, _, _ = self.evaluator.eval_actions(
                    mu, filename=f"{self.logging_prefix}_output_{i+1}"
                )
                logs = {f"{self.logging_prefix}/{k}": v for k, v in logs.items()}
                logs.update({"step": i + 1})
                self.wandb_run.log(logs)
                self.dump_logs(logs)
                if np.all(successes):
                    break  # terminate planning if all success

        return mu, np.full(n_evals, np.inf)  # all actions are valid

    def _plan_batched(self, trans_obs_0, z_obs_g, mu, sigma):
        """Vectorize independent CEM problems over the eval dimension."""
        n_evals = mu.shape[0]
        z_obs_0 = self.wm.encode_obs(trans_obs_0)
        chunk = self.eval_batch_size if self.eval_batch_size else n_evals
        chunk = max(1, min(int(chunk), n_evals))

        for i in range(self.opt_steps):
            losses = torch.empty(n_evals, device=self.device)
            for start in range(0, n_evals, chunk):
                end = min(start + chunk, n_evals)
                e = end - start
                mu_c = mu[start:end]
                sigma_c = sigma[start:end]
                action = torch.empty(
                    e,
                    self.num_samples,
                    self.horizon,
                    self.action_dim,
                    device=self.device,
                )
                for j in range(e):
                    # Keep the same CPU RNG sequence as the sequential planner.
                    action[j] = (
                        torch.randn(
                            self.num_samples, self.horizon, self.action_dim
                        ).to(self.device)
                        * sigma_c[j]
                        + mu_c[j]
                    )
                action[:, 0] = mu_c

                cur_z_obs_0 = {
                    key: arr[start:end].repeat_interleave(self.num_samples, dim=0)
                    for key, arr in z_obs_0.items()
                }
                cur_z_obs_g = {
                    key: arr[start:end].repeat_interleave(self.num_samples, dim=0)
                    for key, arr in z_obs_g.items()
                }
                with torch.no_grad():
                    i_z_obses, _ = self.wm.rollout_from_obs_emb(
                        z_obs_0=cur_z_obs_0,
                        act=action.reshape(
                            e * self.num_samples, self.horizon, self.action_dim
                        ),
                    )

                loss = self.objective_fn(i_z_obses, cur_z_obs_g).view(
                    e, self.num_samples
                )
                topk_vals, topk_idx = torch.topk(
                    loss, k=self.topk, dim=1, largest=False
                )
                gather_idx = topk_idx[..., None, None].expand(
                    -1, -1, self.horizon, self.action_dim
                )
                topk_action = action.gather(1, gather_idx)
                mu[start:end] = topk_action.mean(dim=1)
                sigma[start:end] = topk_action.std(dim=1)
                losses[start:end] = topk_vals[:, 0]

            self.wandb_run.log(
                {
                    f"{self.logging_prefix}/loss": losses.detach().cpu().mean().item(),
                    "step": i + 1,
                }
            )
            if self.evaluator is not None and i % self.eval_every == 0:
                logs, successes, _, _ = self.evaluator.eval_actions(
                    mu, filename=f"{self.logging_prefix}_output_{i+1}"
                )
                logs = {f"{self.logging_prefix}/{k}": v for k, v in logs.items()}
                logs.update({"step": i + 1})
                self.wandb_run.log(logs)
                self.dump_logs(logs)
                if np.all(successes):
                    break

        return mu, np.full(n_evals, np.inf)
