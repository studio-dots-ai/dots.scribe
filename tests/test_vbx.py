"""Unit tests for dots_scribe.vbx (PLDA transform and two-stage AHC + PLDA-VBx)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

scipy = pytest.importorskip("scipy")

from dots_scribe.vbx import (  # noqa: E402
    PLDATransform,
    ahc_plda_vbx_cluster,
    l2_normalize,
    vbx_cluster,
)


def _make_synthetic_plda(
    tmp_path: Path, in_dim: int = 256, lda_dim: int = 128
) -> PLDATransform:
    """Create a well-conditioned diagonal PLDA transform matching WeSpeaker 256->128 scale."""
    tf_path = tmp_path / "xvec_transform.npz"
    plda_path = tmp_path / "plda.npz"

    rng = np.random.default_rng(7)
    # Orthonormal projection from in_dim -> lda_dim
    q, _ = np.linalg.qr(rng.standard_normal((in_dim, lda_dim)))
    np.savez(
        tf_path,
        mean1=np.zeros((in_dim,), dtype=np.float64),
        mean2=np.zeros((lda_dim,), dtype=np.float64),
        lda=q.astype(np.float64),
    )
    # Identity within-class, realistic between-class covariance eigenvalues
    np.savez(
        plda_path,
        mu=np.zeros((lda_dim,), dtype=np.float64),
        tr=np.eye(lda_dim, dtype=np.float64),
        psi=np.linspace(18.0, 1.0, lda_dim, dtype=np.float64),
    )
    return PLDATransform(tf_path, plda_path, lda_dimension=lda_dim)


def _sample_speaker_clusters(
    num_speakers: int,
    chunks_per_speaker: int,
    windows_per_entity: int,
    dim: int = 256,
    noise_std: float = 0.05,
    seed: int = 123,
) -> tuple[np.ndarray, list[int], list[int], list[int]]:
    """Generate separable synthetic speaker x-vectors across multiple chunks."""
    rng = np.random.default_rng(seed)
    # Orthogonal speaker prototypes in R^dim
    proto_full, _ = np.linalg.qr(rng.standard_normal((dim, num_speakers)))
    prototypes = proto_full.T * 3.0  # (S, dim)

    embs: list[np.ndarray] = []
    window_entity_ids: list[int] = []
    entity_chunk_ids: list[int] = []
    entity_true_spk: list[int] = []

    eid = 0
    for c_idx in range(chunks_per_speaker):
        # Permute speaker encounter order inside each chunk
        perm = rng.permutation(num_speakers)
        for true_spk in perm:
            entity_chunk_ids.append(c_idx)
            entity_true_spk.append(int(true_spk))
            for _ in range(windows_per_entity):
                embs.append(
                    prototypes[true_spk] + rng.normal(0.0, noise_std, size=(dim,))
                )
                window_entity_ids.append(eid)
            eid += 1

    return np.vstack(embs), window_entity_ids, entity_chunk_ids, entity_true_spk


def _labels_are_bijection(pred: np.ndarray, truth: list[int]) -> bool:
    fwd: dict[int, int] = {}
    rev: dict[int, int] = {}
    for p, t in zip(pred.tolist(), truth):
        if p in fwd and fwd[p] != t:
            return False
        if t in rev and rev[t] != p:
            return False
        fwd[p] = t
        rev[t] = p
    return True


def test_plda_transform_shapes_and_phi_ordering(tmp_path: Path) -> None:
    plda = _make_synthetic_plda(tmp_path, in_dim=256, lda_dim=128)
    assert plda.phi.shape == (128,)
    assert np.all(np.diff(plda.phi) <= 1e-9)

    x = np.random.default_rng(0).standard_normal((10, 256))
    fea = plda(x)
    assert fea.shape == (10, 128)
    assert np.all(np.isfinite(fea))

    # Directory loading helper finds both .npz files
    loaded = PLDATransform.from_pretrained(tmp_path, subfolder=None, lda_dimension=128)
    np.testing.assert_allclose(loaded(x), fea, atol=1e-10)


def test_vbx_prunes_over_segmented_ahc_init(tmp_path: Path) -> None:
    plda = _make_synthetic_plda(tmp_path, in_dim=256, lda_dim=128)
    embs, _win_eids, _ent_cids, _true_spks = _sample_speaker_clusters(
        num_speakers=3,
        chunks_per_speaker=4,
        windows_per_entity=6,
        dim=256,
        noise_std=0.05,
    )
    fea = plda(embs)
    # Intentionally over-split into 12 initial AHC clusters
    over_init = np.repeat(np.arange(12), 6)
    gamma, pi, elbo = vbx_cluster(
        fea, plda.phi, ahc_init=over_init, fa=0.07, fb=0.8, max_iters=20
    )
    assert gamma.shape == (len(embs), 12)
    assert np.allclose(gamma.sum(axis=1), 1.0, atol=1e-6)
    assert len(elbo) >= 1
    # VBx should prune the 12 over-segmented clusters down to 3 speakers
    active_k = int(np.sum(pi > 1e-7))
    assert active_k == 3


def test_ahc_plda_vbx_recovers_global_speakers_across_chunks(tmp_path: Path) -> None:
    plda = _make_synthetic_plda(tmp_path, in_dim=256, lda_dim=128)
    embs, win_eids, ent_cids, true_spks = _sample_speaker_clusters(
        num_speakers=4,
        chunks_per_speaker=5,
        windows_per_entity=5,
        dim=256,
        noise_std=0.05,
    )

    for amode in ("centroid_cosine", "vbx_posterior"):
        res = ahc_plda_vbx_cluster(
            embs,
            plda,
            entity_ids=win_eids,
            entity_chunk_ids=ent_cids,
            ahc_threshold=0.6,
            fa=0.07,
            fb=0.8,
            constrained_assignment=True,
            assignment_mode=amode,
        )
        assert res.num_clusters == 4
        assert res.centroids.shape == (4, 256)
        assert _labels_are_bijection(res.entity_labels, true_spks)


def test_ahc_plda_vbx_speaker_bounds_and_overflow_fallback(tmp_path: Path) -> None:
    plda = _make_synthetic_plda(tmp_path, in_dim=256, lda_dim=128)
    embs, win_eids, ent_cids, _true_spks = _sample_speaker_clusters(
        num_speakers=4,
        chunks_per_speaker=3,
        windows_per_entity=4,
        dim=256,
        noise_std=0.05,
    )

    # Force exact speaker count smaller than chunk local speaker count (tests overflow fallback)
    res_forced = ahc_plda_vbx_cluster(
        embs,
        plda,
        entity_ids=win_eids,
        entity_chunk_ids=ent_cids,
        num_speakers=2,
        constrained_assignment=True,
    )
    assert res_forced.num_clusters == 2
    assert np.all((res_forced.entity_labels >= 0) & (res_forced.entity_labels < 2))

    # Single-observation edge case
    single = ahc_plda_vbx_cluster(embs[:1], plda)
    assert single.num_clusters == 1
    assert single.entity_labels.tolist() == [0]


def test_l2_normalize_handles_zero_vector_safely() -> None:
    z = np.zeros((3, 8), dtype=np.float64)
    normed = l2_normalize(z)
    assert np.all(np.isfinite(normed))
    assert np.all(normed == 0.0)
