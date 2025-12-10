"""
Script CLI minimal pour calculer les paramètres d'une architecture définie par la config ou par les overrides.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Union

import torch
# torch.profiler imports will be used conditionally inside the profiler function

from config import TrainingConfig, PLANES, MOVES, BOARD_SIZE
from models import count_parameters, get_model_class

def load_config(path: Optional[str]) -> TrainingConfig:
    if path is None:
        return TrainingConfig()
    p = Path(path)
    if p.suffix in ('.yml', '.yaml'):
        return TrainingConfig.from_yaml(path)
    else:
        return TrainingConfig.from_json(path)

def instantiate_model(model_class, filters, conv_blocks, expansion_factor):
    # try full signature, then fallbacks
    attempts = [
        dict(planes=PLANES, filters=filters, moves=MOVES, board_size=BOARD_SIZE, num_blocks=conv_blocks, expansion_factor=expansion_factor),
        dict(planes=PLANES, filters=filters, board_size=BOARD_SIZE, num_blocks=conv_blocks),
        dict(planes=PLANES, filters=filters, num_blocks=conv_blocks),
        dict(planes=PLANES, filters=filters)
    ]
    last_exc = None
    for kw in attempts:
        try:
            return model_class(**kw)
        except TypeError as e:
            last_exc = e
    raise last_exc or TypeError("Impossible d'instancier le modèle")

def _find_first_attr(obj, names):
    """Return first attribute on obj that exists among names or None."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None

def profile_model_with_torch_profiler(model, input_sample, log_dir: Union[str, Path] = "runs/torch_profiler", 
                                     wait=1, warmup=1, active=5, repeat=1):
    """
    Profile with torch.profiler and write TensorBoard traces to log_dir.
    Uses schedule(wait, warmup, active, repeat) to limit overhead and produce actionable traces.
    This variant prints a readable summary in the terminal (key_averages tables)
    and optionally still writes traces if tensorboard handler is desired by editing the code.
    """
    try:
        from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
    except Exception as e:
        print(f"⚠️ torch.profiler unavailable: {e}. Install torch>=1.8.")
        return

    device = next(model.parameters()).device
    input_sample = input_sample.to(device)

    # Prepare log dir
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    prof_schedule = schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    # Use profiler and print key_averages tables in terminal after profiling
    with profile(activities=activities,
                 schedule=prof_schedule,
                 record_shapes=True,
                 with_stack=True,
                 profile_memory=True) as prof:

        # total iterations to run (schedule length)
        total_iters = (wait + warmup + active) * max(1, repeat)
        with torch.no_grad():
            for i in range(total_iters):
                _ = model(input_sample)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                prof.step()

    # Print summaries to terminal
    try:
        ka = prof.key_averages()
        # CPU table
        print("\n=== torch.profiler: operator summary (CPU) ===")
        print(ka.table(sort_by="self_cpu_time_total", row_limit=30))
        # If CUDA present, print CUDA table
        if torch.cuda.is_available():
            print("\n=== torch.profiler: operator summary (CUDA) ===")
            try:
                print(ka.table(sort_by="self_cuda_time_total", row_limit=30))
            except Exception:
                # fallback if no cuda metrics for ops
                pass
        # Memory summary
        print("\n=== torch.profiler: memory summary ===")
        try:
            print(ka.table(sort_by="self_cpu_memory_usage", row_limit=20))
        except Exception:
            try:
                print(ka.table(sort_by="self_cuda_memory_usage", row_limit=20))
            except Exception:
                pass
    except Exception as e:
        print(f"⚠️ Impossible d'afficher le résumé torch.profiler: {e}")

    print(f"\n✅ torch.profiler completed (terminal summary above). Optional traces available in: {log_dir}")

def main():
    parser = argparse.ArgumentParser(description="Calcul du nombre de paramètres pour une architecture définie par config")
    parser.add_argument('--config', type=str, default="configs/training.yaml", help='Chemin vers config JSON ou YAML (optionnel)')
    parser.add_argument('--torch-profile', action='store_true', help='Activer torch.profiler et afficher le résumé dans le terminal')
    parser.add_argument('--profiler-logdir', type=str, default="runs/torch_profiler", help='Répertoire pour traces torch.profiler (optionnel)')
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"Erreur chargement config: {e}", file=sys.stderr)
        return 2

    model_class = get_model_class(cfg.model_name)
    if model_class is None:
        print(f"Model inconnu: {cfg.model_name}. Choix: MobileGoNetV2, ECAGoNet, HybridGoNet, GoResNet, SEGoNet, GhostGoNet, GoNetwork, MiniResGoNetCompact", file=sys.stderr)
        return 3

    try:
        net = instantiate_model(model_class, cfg.filters, cfg.conv_blocks, getattr(cfg, 'expansion_factor', 2))
    except Exception as e:
        print(f"Erreur instanciation modèle: {e}", file=sys.stderr)
        return 4

    params = count_parameters(net)
    print(f"Model: {cfg.model_name}")
    print(f" filters       : {cfg.filters}")
    print(f" conv_blocks   : {cfg.conv_blocks}")
    print(f" planes/moves/board_size (const): {PLANES} / {MOVES} / {BOARD_SIZE}")
    print(f" Total params  : {params:,}")

    # Profiling option (torch.profiler only)
    if args.torch_profile:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net = net.to(device)
        dummy = torch.randn(1, PLANES, BOARD_SIZE, BOARD_SIZE, device=device)
        profile_model_with_torch_profiler(net, dummy, log_dir=args.profiler_logdir, wait=1, warmup=1, active=5, repeat=1)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())