"""Perturbation response computed from the final solver state, saving only the required channels."""

import json
from pathlib import Path

import numpy as np

from d03_mirror import material_nodes


EPSILONS = (1e-15, 1e-14, 1e-12)
RESPONSE_KEYS = ("d_max_abs", "uy_max_relative")


def terminal_observer(reference, outdir):
    reference, outdir = Path(reference), Path(outdir)

    def observe(state):
        with np.load(reference, allow_pickle=False) as baseline:
            if (int(baseline["N"]), float(baseline["a"]), float(baseline["wppm"])) != (state["N"], state["a"], state["wppm"]):
                raise ValueError("Perturbation reference has different case parameters")
            active = baseline["active"]
            base_d, base_uy = baseline["d"], baseline["u"][..., 1]
            base_s, base_step, base_count = float(baseline["s"]), int(baseline["step"]), int(baseline["count"])
        s, n = state["s"], state["N"]
        matching_mask = bool(np.array_equal(active, state["active"]))
        comparable = matching_mask and s == base_s and s > 0
        metrics, locations = dict.fromkeys(RESPONSE_KEYS), {}
        if comparable:
            nodes = material_nodes(active)
            pairs = ((state["d"], base_d), (state["uy"], base_uy))
            for key, (perturbed, nominal) in zip(RESPONSE_KEYS, pairs):
                delta = np.abs(perturbed-nominal)
                if key == "uy_max_relative":
                    delta = np.where(nodes, delta, 0.)
                j, i = np.unravel_index(np.argmax(delta), delta.shape)
                absolute = float(delta[j, i])
                value = absolute/s if key == "uy_max_relative" else absolute
                if np.isfinite(value):
                    metrics[key] = value
                    if absolute > 0.:
                        locations[key] = dict(x=float(i/n), y=float(j/n), absolute=absolute,
                                              perturbed=float(perturbed[j, i]), nominal=float(nominal[j, i]))
        # Verification already used the in-memory FP64 values; the archive stores only the two requested channels.
        with (outdir/"perturbation_state.npz").open("xb") as stream:
            np.savez_compressed(stream, d=state["d"].astype(np.float32), uy=state["uy"].astype(np.float32),
                                s=s, step=state["step"], count=state["count"], N=n, a=state["a"],
                                psi=state["psi"], wppm=state["wppm"], epsilon=state["epsilon"], seed=state["seed"])
        result = dict(reference=str(reference), epsilon=state["epsilon"], seed=state["seed"],
                      mask_match=matching_mask, same_load=s == base_s, comparable=comparable,
                      s=s, step=state["step"], count=state["count"],
                      reference_s=base_s, reference_step=base_step, reference_count=base_count,
                      metrics=metrics, locations=locations)
        with (outdir/"perturbation_response.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")

    return observe
