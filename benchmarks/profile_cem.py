import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gym
import hydra
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from env.venv import SubprocVectorEnv
from plan import DummyWandbRun, PlanWorkspace, load_model
from utils import seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "layer1", "layer2"], default="baseline")
    parser.add_argument("--n-evals", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=300)
    parser.add_argument("--opt-steps", type=int, default=30)
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--config-name", default="plan_point_maze.yaml")
    parser.add_argument("--model-name", default="point_maze")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--actions-out", default=None)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    ckpt_base = str(repo / "checkpoints")
    overrides = [
        f"model_name={args.model_name}",
        f"ckpt_base_path={ckpt_base}",
        f"n_evals={args.n_evals}",
        "n_plot_samples=1",
        f"seed={args.seed}",
        f"planner.sub_planner.num_samples={args.num_samples}",
        f"planner.sub_planner.opt_steps={args.opt_steps}",
        f"planner.sub_planner.topk={args.topk}",
    ]
    with initialize_config_dir(config_dir=str(repo / "conf"), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=overrides)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    cfg_dict["saved_folder"] = str(repo / "results" / "raw" / "profile_cem")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_path = Path(ckpt_base) / "outputs" / args.model_name
    model_cfg = OmegaConf.load(model_path / "hydra.yaml")
    seed(cfg_dict["seed"])
    _, dset = hydra.utils.call(
        model_cfg.env.dataset,
        num_hist=model_cfg.num_hist,
        num_pred=model_cfg.num_pred,
        frameskip=model_cfg.frameskip,
    )
    dset = dset["valid"]
    model = load_model(
        model_path / "checkpoints" / f"model_{cfg_dict['model_epoch']}.pth",
        model_cfg,
        model_cfg.num_action_repeat,
        device=device,
    )
    env = SubprocVectorEnv(
        [
            lambda: gym.make(
                model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs
            )
            for _ in range(cfg_dict["n_evals"])
        ]
    )
    ws = PlanWorkspace(
        cfg_dict=cfg_dict,
        wm=model,
        dset=dset,
        env=env,
        env_name=model_cfg.env.name,
        frameskip=model_cfg.frameskip,
        wandb_run=DummyWandbRun(),
    )
    planner = ws.planner.sub_planner if hasattr(ws.planner, "sub_planner") else ws.planner
    if hasattr(planner, "use_precomputed_obs"):
        planner.use_precomputed_obs = args.mode != "baseline"
    if hasattr(planner, "batch_evals"):
        planner.batch_evals = args.mode == "layer2"
    if hasattr(planner, "eval_batch_size"):
        planner.eval_batch_size = args.eval_batch_size
    planner.evaluator = None

    prof = None
    if args.profile:
        from torch.profiler import ProfilerActivity, profile
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        prof.start()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    actions, _ = planner.plan(ws.obs_0, ws.obs_g, actions=None)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if prof is not None:
        prof.stop()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    if args.actions_out:
        np.save(args.actions_out, actions.detach().cpu().numpy())
    success_message = None
    if args.evaluate:
        logs, successes, _, _ = ws.evaluator.eval_actions(actions, save_video=False, filename="profile_eval")
        success_message = {"metrics": logs, "success": np.asarray(successes).tolist()}
    print(
        "RESULT",
        {
            "mode": args.mode,
            "n_evals": args.n_evals,
            "num_samples": args.num_samples,
            "opt_steps": args.opt_steps,
            "topk": args.topk,
            "elapsed_s": elapsed,
            "actions_shape": tuple(actions.shape),
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "validation": success_message,
        },
    )


if __name__ == "__main__":
    main()