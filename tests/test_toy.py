import torch

from looped_interp import LoopTap, decision_iteration, kl_to_final, load_toy, loop_logits
from looped_interp.causal import ablation_effects, persistence
from looped_interp.hooks import at_loops, project_out
from looped_interp.models import verify_handle
from looped_interp.sae import Standardizer, cross_loop_fvu, fvu, train_sae


def _ids(b=4, s=12):
    return torch.randint(0, 64, (b, s), generator=torch.Generator().manual_seed(1))


def test_tap_counts_loops_and_matches_model():
    h = load_toy(n_loops=4)
    verify_handle(h)
    logits, tap = LoopTap.run(h, _ids())
    assert tap.n_loops == 4
    assert tap.stacked_ends().shape == (4, 4, 12, 48)
    assert tap.stacked_updates().shape == (4, 4, 12, 48)
    # loop t+1 starts from where loop t ended
    assert torch.allclose(tap.starts[1], tap.ends[0])
    # the last loop's readout is the model's output
    assert torch.allclose(loop_logits(h, tap.stacked_ends())[-1], logits, atol=1e-5)


def test_no_edit_leaves_output_unchanged():
    h = load_toy()
    a, _ = LoopTap.run(h, _ids())
    b, _ = LoopTap.run(h, _ids(), edit_fn=lambda i, s: None)
    assert torch.equal(a, b)


def test_edit_changes_output_and_only_at_chosen_loop():
    h = load_toy()
    d = torch.randn(48, generator=torch.Generator().manual_seed(0))
    clean, ctap = LoopTap.run(h, _ids())
    edited, etap = LoopTap.run(h, _ids(), edit_fn=at_loops({1}, project_out(d)))
    assert not torch.allclose(clean, edited)
    assert torch.allclose(ctap.ends[0], etap.ends[0])          # before the edit: identical
    assert (etap.ends[1] @ (d / d.norm())).abs().max() < 1e-4  # direction removed


def test_decision_iteration():
    # 3 loops, 1 sequence, 2 positions, vocab 3
    lg = torch.zeros(3, 1, 2, 3)
    lg[0, 0, 0, 1] = lg[1, 0, 0, 2] = lg[2, 0, 0, 2] = 1   # settles at loop 1
    lg[:, 0, 1, 0] = 1                                    # settled from loop 0
    assert decision_iteration(lg).tolist() == [[1, 0]]
    kl = kl_to_final(lg)
    assert kl[-1].abs() < 1e-6 and kl[0] > 0


def test_sae_learns_sparse_data():
    g = torch.Generator().manual_seed(0)
    dictionary = torch.randn(64, 16, generator=g)
    codes = torch.zeros(4000, 64)
    idx = torch.randint(0, 64, (4000, 3), generator=g)
    codes.scatter_(1, idx, torch.rand(4000, 3, generator=g) + 0.5)
    x = Standardizer.fit(codes @ dictionary)(codes @ dictionary)
    sae = train_sae(x, n_features=128, k=3, steps=1500, lr=1e-3)
    assert fvu(sae, x) < 0.2


def test_cross_loop_fvu_shapes():
    h = load_toy()
    _, tap = LoopTap.run(h, _ids(16, 16))
    u = tap.stacked_updates()
    res = cross_loop_fvu(u.reshape(4, -1, 48), n_features=96, k=8, steps=100)
    assert len(res["per_loop"]) == 4 and len(res["per_loop"][0]) == 4
    assert len(res["shared"]) == 4


def test_causal_metrics_run():
    h = load_toy()
    d = torch.randn(48, generator=torch.Generator().manual_seed(0))
    p = persistence(h, _ids(), d, loop=0)
    assert -1.5 < p < 1.5
    eff = ablation_effects(h, _ids(), d)
    assert len(eff["single_loop_kl"]) == 4 and eff["all_loops_kl"] > 0


def test_inkling_layout_indexing():
    from looped_interp.inkling import LoopLayout, loop_states

    lay = LoopLayout()
    assert lay.n_visits == 48
    assert lay.pass_start_visits() == [6, 18, 30]
    assert lay.pass_end_visits() == [17, 29, 41]
    # hidden state i is filled with the value i, so indices can be read back
    for extra in (0, 1):  # without / with an embeddings entry first
        hs = tuple(torch.full((1, 2, 3), float(i)) for i in range(48 + extra))
        starts, ends = loop_states(hs, lay)
        assert ends[:, 0, 0, 0].tolist() == [17.0 + extra, 29.0 + extra, 41.0 + extra]
        # every pass restarts from the prelude output (the state after layer 5)
        assert starts[:, 0, 0, 0].tolist() == [5.0 + extra] * 3
    try:
        loop_states(tuple(torch.zeros(1) for _ in range(24)), lay)
        assert False
    except ValueError:
        pass


def test_update_fn_identity_and_zero():
    h = load_toy()
    clean, ctap = LoopTap.run(h, _ids())
    same, _ = LoopTap.run(h, _ids(), update_fn=lambda i, u: u.clone())
    assert torch.allclose(clean, same, atol=1e-5)
    # the update handed to update_fn is loop output minus loop input
    seen = []
    LoopTap.run(h, _ids(), update_fn=lambda i, u: seen.append(u.clone()))
    assert torch.allclose(torch.stack(seen), ctap.stacked_updates(), atol=1e-5)
    # zeroing every update leaves the state at the embeddings, so every loop ends where it started
    _, ztap = LoopTap.run(h, _ids(), update_fn=lambda i, u: torch.zeros_like(u))
    assert torch.allclose(ztap.ends[-1], ztap.starts[0], atol=1e-6)


def test_sae_aux_loss_and_callable_data():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3000, 16, generator=g)
    # dead_after=0 marks every feature that did not fire in the last batch as dead, so the aux path runs
    sae = train_sae(lambda b: x[torch.randint(0, 3000, (b,))], n_features=64, k=4, steps=60, batch=256,
                    lr=1e-3, dead_after=0)
    assert torch.isfinite(sae(x)[0]).all() and 0 < fvu(sae, x) < 1.5
