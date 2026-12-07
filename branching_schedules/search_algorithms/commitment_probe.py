"""Fork one trajectory at a chosen step and let the branches finish independently.

Beam search cannot answer when a design commits, because it branches at step 0
and applies a top-k selection before any later branch point. Here a single
trajectory is denoised quietly to ``branch_step``, forked ``n_branch`` ways, and
each fork run to completion with no scoring in between. Divergence among the
forks is then attributable to the fork alone.
"""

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


class CommitmentProbe(BaseSearch):
    """Single fork at a configurable step, no selection."""

    def search(self, batch: dict) -> dict:
        ctx = self.build_search_context(batch)
        cfg = self.inf_cfg.search.get("commitment_probe", {})
        t = cfg.get("branch_step", None)
        n_branch = cfg.get("n_branch", 4)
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

        logger.info(f"[CommitmentProbe] nsamples={nsamples}, fork at {t}/{ctx.nsteps}, "
                    f"n_branch={n_branch}")

        xt, x_1_pred = chunked_partial_simulation(
            self.proteina, batch=batch, xt=xt, x_1_pred=None, mask=mask,
            max_batch_size=ctx.max_batch_size,
            predict_for_sampling=ctx.predict_fn, start_step=0, end_step=t,
            ts=ctx.ts, gt=ctx.gt, self_cond=ctx.self_cond,
            simulation_step_params=ctx.simulation_step_params,
            device=ctx.device, guidance_w=ctx.guidance_w, ag_ratio=ctx.ag_ratio,
        )

        xt = tile_tensor_dict(xt, n_branch)
        x_1_pred = tile_tensor_dict(x_1_pred, n_branch) if x_1_pred is not None else None
        tags = expand_tags_for_branches(tags, 1, n_branch, start_step=t, end_step=ctx.nsteps)

        xt, _ = chunked_partial_simulation(
            self.proteina, batch=tile_batch(batch, n_branch), xt=xt, x_1_pred=x_1_pred,
            mask=mask.repeat(n_branch, 1),
            max_batch_size=ctx.max_batch_size,
            predict_for_sampling=ctx.predict_fn, start_step=t, end_step=ctx.nsteps,
            ts=ctx.ts, gt=ctx.gt, self_cond=ctx.self_cond,
            simulation_step_params=ctx.simulation_step_params,
            device=ctx.device, guidance_w=ctx.guidance_w, ag_ratio=ctx.ag_ratio,
        )

        forks = sample_formatting(
            x=xt,
            extra_info={"mask": mask.repeat(n_branch, 1)},
            ret_mode="coors37_n_aatype",
            data_modes=list(self.proteina.cfg_exp.product_flowmatcher),
            autoencoder=getattr(self.proteina, "autoencoder", None),
        )
        if batch.get("prepend_target", False) and not hasattr(self.proteina, "ligand"):
            forks = prepend_target_to_samples(forks, batch)
        forks["metadata_tag"] = tags

        expected = nsamples * n_branch
        actual = forks["coors"].shape[0]
        assert actual == expected, f"Expected {expected} forks, got {actual}"

        logger.info(f"[CommitmentProbe] Complete | {actual} forks from {nsamples} trajectories")
        return {"lookahead": None, "final": forks}
