"""Black-box hyper-parameter search for the decensor schedule (Optuna TPE when available, deterministic random search
otherwise). `score_fn(params) -> float` is minimized; the caller decides what it measures (KL divergence, refusal rate
from a GGUF, or a weighted combination).

Kept dependency-free by default so the pipeline works without Optuna; install `optuna` to get TPE.
"""
import random


def search_schedule(score_fn, space, n_trials=30, seed=0):
    """space: {name: (kind, lo, hi)} with kind in {"float","int","log"}. Returns (best_params, best_score, history)."""
    history = []
    best = (None, float("inf"))
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except Exception:
        optuna = None

    if optuna is not None:
        def objective(trial):
            params = {}
            for name, (kind, lo, hi) in space.items():
                if kind == "int":
                    params[name] = trial.suggest_int(name, int(lo), int(hi))
                else:
                    params[name] = trial.suggest_float(name, float(lo), float(hi), log=(kind == "log"))
            s = float(score_fn(params))
            history.append((s, params))
            return s
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials)
        return study.best_params, study.best_value, history

    rng = random.Random(seed)
    for _ in range(n_trials):
        params = {}
        for name, (kind, lo, hi) in space.items():
            if kind == "int":
                params[name] = rng.randint(int(lo), int(hi))
            elif kind == "log":
                import math
                params[name] = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            else:
                params[name] = rng.uniform(float(lo), float(hi))
        s = float(score_fn(params))
        history.append((s, params))
        if s < best[1]:
            best = (params, s)
    return best[0], best[1], history