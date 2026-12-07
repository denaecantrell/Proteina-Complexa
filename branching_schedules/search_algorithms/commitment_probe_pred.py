"""Distance from a finished design to the prediction the model held at the fork.

The sibling probe asks whether independent continuations of a trajectory agree
with each other. This asks the sharper question: at step t the model already
holds x_1_pred, its own estimate of the finished structure. If the run converges
to that estimate, the design was decided at t whatever sampling remains.

Three groups leave one job, all descended from a single noise draw:

    -pred{t}           x_1_pred read off at the fork
    -s{t}to{T}br{k}    n_branch continuations of the forked state
    -ctrl              the same trajectory continued past t, never tiled

With pin_control_rng the generator state is saved after the first segment and
restored before the control is continued, so the control consumes the draws an
uninterrupted run would have taken from t onward and comes out the same at
every t. Off by default: the branches are what the probe measures, and the
control is only a reference.

The control is the trajectory itself, carried past t without being forked.
It is what the run would have produced had nothing branched. Forking tiles the
state into a batch n_branch times larger, which changes how the sampler chunks
its work, so a gap between the control and the branches would mean the fork is
not inert. Being a continuation of the same state, the control is exchangeable
with any branch, so its distance to them should track the sibling spread.
"""

import torch
from loguru import logger

from proteinfoundation.search.base_search import BaseSearch
from proteinfoundation.search.search_utils import (
    chunked_partial_simulation,
    expand_tags_for_branches,
    make_initial_search_tags,
    tile_batch,
    tile_tensor_dict,
)
from proteinfoundation.utils.sample_utils import prepend_target_to_samples, sample_formatting


def _rng_state(device):
    cuda = torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None
    return torch.get_rng_state(), cuda


def _restore_rng(state, device):
    cpu, cuda = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)


class CommitmentProbePred(BaseSearch):
    """One fork, the prediction at the fork, and an unforked control."""

    def search(self, batch: dict) -> dict:
        ctx = self.build_search_context(batch)
        cfg = self.inf_cfg.search.get("commitment_probe", {})
        t = cfg.get("branch_step", None)
        n_branch = cfg.get("n_branch", 4)
        with_control = cfg.get("control", True)
        pin_control_rng = cfg.get("pin_control_rng", False)
        if t is None:
            raise ValueError("commitment_probe requires search.commitment_probe.branch_step")
        if not 0 < t < ctx.nsteps:
            raise ValueError(f"branch_step must lie in (0, {ctx.nsteps}), got {t}")

        mask = batch["mask"]
        nsamples, n = mask.shape
        xt = self.proteina.fm.sample_noise(
            n, shape=(nsamples,), device=ctx.device, mask=mask
        )
        tags = make_initial_search_tags("probe", nsamples)

        logger.info(f"[CommitmentProbePred] nsamples={nsamples}, fork at {t}/{ctx.nsteps}, "
                    f"n_branch={n_branch}, control={with_control}")

        sim = dict(
            predict_for_sampling=ctx.predict_fn, ts=ctx.ts, gt=ctx.gt,
            self_cond=ctx.self_cond, simulation_step_params=ctx.simulation_step_params,
            device=ctx.device, guidance_w=ctx.guidance_w, ag_ratio=ctx.ag_ratio,
            max_batch_size=ctx.max_batch_size,
        )
        fmt = dict(
            ret_mode="coors37_n_aatype",
            data_modes=list(self.proteina.cfg_exp.product_flowmatcher),
            autoencoder=getattr(self.proteina, "autoencoder", None),
        )

        xt, x_1_pred = chunked_partial_simulation(
            self.proteina, batch=batch, xt=xt, x_1_pred=None, mask=mask,
            start_step=0, end_step=t, **sim,
        )
        if x_1_pred is None:
            raise RuntimeError(
                f"no x_1_pred returned at step {t}; this probe has nothing to measure"
            )

        # The control continues the same trajectory past t without being forked.
        # Taken here, after the first segment, so it starts from the forked
        # state rather than from the initial noise.
        xc = tile_tensor_dict(xt, 1) if with_control else None
        rng = _rng_state(ctx.device) if with_control and pin_control_rng else None

        groups = []

        # The model's guess at the fork, before any of it is committed to.
        pred = sample_formatting(x=x_1_pred, extra_info={"mask": mask}, **fmt)
        if batch.get("prepend_target", False) and not hasattr(self.proteina, "ligand"):
            pred = prepend_target_to_samples(pred, batch)
        groups.append((pred, [f"{tag}-pred{t}" for tag in tags]))

        xb = tile_tensor_dict(xt, n_branch)
        xp = tile_tensor_dict(x_1_pred, n_branch)
        xb, _ = chunked_partial_simulation(
            self.proteina, batch=tile_batch(batch, n_branch), xt=xb, x_1_pred=xp,
            mask=mask.repeat(n_branch, 1), start_step=t, end_step=ctx.nsteps, **sim,
        )
        forks = sample_formatting(x=xb, extra_info={"mask": mask.repeat(n_branch, 1)}, **fmt)
        if batch.get("prepend_target", False) and not hasattr(self.proteina, "ligand"):
            # tile_tensor_dict lays the branches out as [s0, s1, .., s0, s1, ..],
            # which is the tile layout, not the interleaved default.
            forks = prepend_target_to_samples(forks, batch, repeat_mode="tile")
        groups.append((forks, expand_tags_for_branches(tags, 1, n_branch,
                                                       start_step=t, end_step=ctx.nsteps)))

        if with_control:
            if rng is not None:
                _restore_rng(rng, ctx.device)
            xc, _ = chunked_partial_simulation(
                self.proteina, batch=batch, xt=xc, x_1_pred=x_1_pred, mask=mask,
                start_step=t, end_step=ctx.nsteps, **sim,
            )
            ctrl = sample_formatting(x=xc, extra_info={"mask": mask}, **fmt)
            if batch.get("prepend_target", False) and not hasattr(self.proteina, "ligand"):
                ctrl = prepend_target_to_samples(ctrl, batch)
            groups.append((ctrl, [f"{tag}-ctrl" for tag in tags]))

        out = {}
        for key in groups[0][0]:
            vals = [g[key] for g, _ in groups]
            out[key] = torch.cat(vals, dim=0) if torch.is_tensor(vals[0]) else \
                [x for v in vals for x in v]
        out["metadata_tag"] = [tag for _, ts in groups for tag in ts]

        expected = nsamples * (1 + n_branch + int(with_control))
        actual = out["coors"].shape[0]
        assert actual == expected, f"Expected {expected} samples, got {actual}"

        logger.info(f"[CommitmentProbePred] Complete | {actual} samples "
                    f"({nsamples} pred, {nsamples * n_branch} forks, "
                    f"{nsamples * int(with_control)} control)")
        return {"lookahead": None, "final": out}
