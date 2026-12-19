"""Two-stage AHC + PLDA-VBx speaker clustering for long-audio stitching.

Implements a two-stage clustering framework based on
``pyannote/speaker-diarization-community-1``:

1. Project 256-dim WeSpeaker ResNet34-LM x-vectors into the pretrained PLDA
   latent space (centering, length-normalization, LDA, PLDA whitening).
2. Stage 1 — Agglomerative Hierarchical Clustering (AHC) with centroid linkage
   and Euclidean distance on L2-normalized x-vectors to obtain initial speaker
   clusters.
3. Stage 2 — Variational Bayes clustering (VBx) over the PLDA features to
   automatically prune redundant clusters (``pi > 1e-7``) and estimate global
   speaker centroids.

Modified for dots.scribe to aggregate window scores per local speaker and
support per-chunk assignment. See THIRD_PARTY_NOTICES.md for upstream notices.

Third-party attribution:
- VBx algorithm derived from BUTSpeechFIT/VBx (Apache-2.0):
  Landini et al., "Bayesian HMM clustering of x-vector sequences (VBx) in
  speaker diarization: theory, implementation and analysis on standard tasks",
  Computer Speech & Language, 2022.
- pyannote.audio VBx utilities (Apache-2.0) and clustering pipeline (MIT).
- PLDA parameters from ``pyannote/speaker-diarization-community-1`` (CC-BY-4.0).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_PLDA_REPO = "pyannote/speaker-diarization-community-1"
DEFAULT_PLDA_SUBFOLDER = "plda"


def _import_scipy() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    try:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.linalg import eigh
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist
        from scipy.special import logsumexp, softmax
    except ImportError as exc:
        raise RuntimeError(
            "Long-audio speaker clustering requires SciPy. "
            "Install with: pip install 'dots.scribe[long-audio]'"
        ) from exc
    return fcluster, linkage, eigh, linear_sum_assignment, cdist, logsumexp, softmax


def l2_normalize(vectors: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or rows of a 2D matrix safely."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, eps)
    raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")


class PLDATransform:
    """Pretrained x-vector LDA + PLDA whitening projection for VBx."""

    def __init__(
        self,
        transform_npz: str | Path,
        plda_npz: str | Path,
        *,
        lda_dimension: int = 128,
    ) -> None:
        with np.load(transform_npz) as x_data:
            self._mean1 = np.asarray(x_data["mean1"], dtype=np.float64)
            self._mean2 = np.asarray(x_data["mean2"], dtype=np.float64)
            self._lda = np.asarray(x_data["lda"], dtype=np.float64)

        with np.load(plda_npz) as p_data:
            plda_mu = np.asarray(p_data["mu"], dtype=np.float64)
            plda_tr = np.asarray(p_data["tr"], dtype=np.float64)
            plda_psi = np.asarray(p_data["psi"], dtype=np.float64)

        # Within-class (W) and between-class (B) covariance matrices
        within_cov = np.linalg.inv(plda_tr.T @ plda_tr)
        between_cov = np.linalg.inv((plda_tr.T / plda_psi) @ plda_tr)

        # Generalized eigendecomposition sorted in descending discriminative order
        _, _, eigh, _, _, _, _ = _import_scipy()
        acvar, wccn = eigh(between_cov, within_cov)
        self._plda_mu = plda_mu
        self._plda_psi = acvar[::-1]
        self._plda_tr = wccn.T[::-1]
        self.lda_dimension = min(int(lda_dimension), int(self._lda.shape[1]))

    @property
    def phi(self) -> np.ndarray:
        """Between-class covariance diagonal in the whitened PLDA space."""
        return self._plda_psi[: self.lda_dimension]

    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        """Project raw ``(N, D_in)`` x-vectors to ``(N, lda_dimension)`` PLDA features."""
        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        in_dim, out_dim = self._lda.shape
        x_centered = np.sqrt(float(in_dim)) * l2_normalize(x - self._mean1)
        x_lda = np.sqrt(float(out_dim)) * l2_normalize(
            x_centered @ self._lda - self._mean2
        )
        return (x_lda - self._plda_mu) @ self._plda_tr.T[:, : self.lda_dimension]

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path = DEFAULT_PLDA_REPO,
        *,
        subfolder: str | None = DEFAULT_PLDA_SUBFOLDER,
        lda_dimension: int = 128,
        hf_token: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> PLDATransform:
        """Load PLDA ``xvec_transform.npz`` and ``plda.npz`` from disk or HF Hub."""
        local = Path(checkpoint)
        if local.is_dir():
            candidates = [
                local / subfolder if subfolder else local,
                local,
            ]
            for base in candidates:
                tf_path = base / "xvec_transform.npz"
                plda_path = base / "plda.npz"
                if tf_path.is_file() and plda_path.is_file():
                    return cls(tf_path, plda_path, lda_dimension=lda_dimension)
            raise FileNotFoundError(
                f"Could not find xvec_transform.npz and plda.npz under {local}"
            )

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "Downloading PLDA weights from Hugging Face Hub requires "
                "huggingface-hub. Install with: pip install 'dots.scribe[long-audio]'"
            ) from exc

        resolved_token = hf_token or os.environ.get("HF_TOKEN")
        try:
            tf_file = hf_hub_download(
                repo_id=str(checkpoint),
                filename="xvec_transform.npz",
                subfolder=subfolder,
                token=resolved_token,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
            plda_file = hf_hub_download(
                repo_id=str(checkpoint),
                filename="plda.npz",
                subfolder=subfolder,
                token=resolved_token,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download PLDA parameters from {checkpoint!r}. "
                "If using pyannote/speaker-diarization-community-1, accept the "
                "model terms on Hugging Face and set HF_TOKEN (or pass a local "
                "plda directory via --plda-model)."
            ) from exc
        return cls(tf_file, plda_file, lda_dimension=lda_dimension)


def vbx_cluster(
    features: np.ndarray,
    phi: np.ndarray,
    *,
    ahc_init: np.ndarray,
    fa: float = 0.07,
    fb: float = 0.8,
    max_iters: int = 20,
    epsilon: float = 1e-4,
    init_smoothing: float = 7.0,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Run Variational Bayes GMM clustering (VBx) on PLDA-projected x-vectors.

    Args:
        features: ``(T, D)`` PLDA-projected x-vectors.
        phi: ``(D,)`` between-class covariance diagonal.
        ahc_init: ``(T,)`` 0-indexed initial cluster labels from AHC.
        fa: Acoustic scaling factor ``Fa``.
        fb: Speaker regularization factor ``Fb`` controlling cluster pruning.
        max_iters: Maximum VB iterations (default 20).
        epsilon: ELBO convergence tolerance.
        init_smoothing: Softmax temperature applied to one-hot AHC initialization.

    Returns:
        ``(gamma, pi, elbo_history)`` where ``gamma`` has shape ``(T, K_init)``
        and ``pi`` has shape ``(K_init,)``.
    """
    _, _, _, _, _, logsumexp, softmax = _import_scipy()
    x = np.asarray(features, dtype=np.float64)
    phi_vec = np.asarray(phi, dtype=np.float64)
    num_frames, dim = x.shape

    _, compact_init = np.unique(
        np.asarray(ahc_init, dtype=np.int64), return_inverse=True
    )
    num_init = int(compact_init.max()) + 1

    qinit = np.zeros((num_frames, num_init), dtype=np.float64)
    qinit[np.arange(num_frames), compact_init] = 1.0
    if init_smoothing >= 0.0:
        gamma = softmax(qinit * float(init_smoothing), axis=1)
    else:
        gamma = qinit

    pi = np.full((num_init,), 1.0 / float(num_init), dtype=np.float64)

    g_const = -0.5 * (np.sum(x**2, axis=1, keepdims=True) + dim * np.log(2.0 * np.pi))
    v_sqrt = np.sqrt(np.maximum(phi_vec, 0.0))
    rho = x * v_sqrt

    elbo_history: list[float] = []
    eps_pi = 1e-8
    fa_over_fb = float(fa) / max(float(fb), 1e-12)

    for iteration in range(max(1, int(max_iters))):
        gamma_sum = gamma.sum(axis=0, keepdims=True).T  # (K, 1)
        inv_l = 1.0 / (1.0 + fa_over_fb * gamma_sum * phi_vec)  # (K, D)
        alpha = fa_over_fb * inv_l * (gamma.T @ rho)  # (K, D)

        log_p = float(fa) * (
            rho @ alpha.T - 0.5 * (inv_l + alpha**2) @ phi_vec + g_const
        )  # (T, K)

        log_pi = np.log(pi + eps_pi)
        log_p_x = logsumexp(log_p + log_pi, axis=-1)
        total_llh = float(np.sum(log_p_x))

        gamma = np.exp(log_p + log_pi - log_p_x[:, np.newaxis])
        pi_sum = np.sum(gamma, axis=0)
        pi = pi_sum / max(float(pi_sum.sum()), 1e-12)

        elbo = total_llh + 0.5 * float(fb) * float(
            np.sum(np.log(inv_l) - inv_l - alpha**2 + 1.0)
        )
        elbo_history.append(elbo)

        if iteration > 0 and (elbo - elbo_history[-2]) < epsilon:
            break

    return gamma, pi, elbo_history


def _spherical_kmeans(
    unit_embeddings: np.ndarray,
    num_clusters: int,
    *,
    n_init: int = 5,
    max_iters: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic spherical K-Means++ in pure NumPy (zero sklearn dependency)."""
    n_samples = unit_embeddings.shape[0]
    k = max(1, min(int(num_clusters), n_samples))
    if k == 1:
        return np.zeros((n_samples,), dtype=np.int64)
    if k == n_samples:
        return np.arange(n_samples, dtype=np.int64)

    rng = np.random.default_rng(seed)
    best_labels: np.ndarray | None = None
    best_inertia = float("inf")

    for _ in range(max(1, n_init)):
        # K-Means++ initialization on Euclidean distance over unit sphere
        centers = np.empty((k, unit_embeddings.shape[1]), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = unit_embeddings[first_idx]
        min_sq_dist = np.sum((unit_embeddings - centers[0]) ** 2, axis=1)

        for c_idx in range(1, k):
            total = float(min_sq_dist.sum())
            if total <= 1e-12:
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = min_sq_dist / total
                next_idx = int(rng.choice(n_samples, p=probs))
            centers[c_idx] = unit_embeddings[next_idx]
            sq_dist = np.sum((unit_embeddings - centers[c_idx]) ** 2, axis=1)
            min_sq_dist = np.minimum(min_sq_dist, sq_dist)

        labels = np.zeros((n_samples,), dtype=np.int64)
        for _step in range(max_iters):
            sims = unit_embeddings @ centers.T
            new_labels = np.argmax(sims, axis=1).astype(np.int64)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for c_idx in range(k):
                mask = labels == c_idx
                if np.any(mask):
                    centers[c_idx] = l2_normalize(unit_embeddings[mask].mean(axis=0))

        dists = 1.0 - np.sum(unit_embeddings * centers[labels], axis=1)
        inertia = float(dists.sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels

    assert best_labels is not None
    _, compact = np.unique(best_labels, return_inverse=True)
    return compact.astype(np.int64)


def _resolve_cluster_bounds(
    num_items: int,
    *,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> tuple[int | None, int, int]:
    if num_items <= 0:
        return 0, 0, 0
    if num_speakers is not None:
        if num_speakers < 1:
            raise ValueError(f"num_speakers must be >= 1, got {num_speakers}.")
        clamped = max(1, min(num_items, int(num_speakers)))
        return clamped, clamped, clamped

    lo = max(1, min(num_items, int(min_speakers or 1)))
    hi = max(1, min(num_items, int(max_speakers or num_items)))
    if lo > hi:
        raise ValueError(f"min_speakers ({lo}) must be <= max_speakers ({hi}).")
    target = lo if lo == hi else None
    return target, lo, hi


@dataclass
class VBxClusterResult:
    """Output of two-stage AHC + PLDA-VBx clustering and speaker assignment."""

    num_clusters: int
    centroids: np.ndarray  # (K, D) global centroids in 256-d x-vector space
    entity_labels: (
        np.ndarray
    )  # (M,) 0-indexed global speaker cluster per (chunk, local_spk)
    entity_scores: np.ndarray  # (M, K) similarity/posterior score matrix
    ahc_num_clusters: int
    vbx_num_clusters: int


def ahc_plda_vbx_cluster(
    embeddings: np.ndarray,
    plda: PLDATransform,
    *,
    entity_ids: Sequence[int] | None = None,
    entity_chunk_ids: Sequence[int] | None = None,
    ahc_threshold: float = 0.65,
    fa: float = 0.22,
    fb: float = 0.8,
    max_iters: int = 20,
    init_smoothing: float = 7.0,
    min_cluster_weight: float = 1e-7,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    constrained_assignment: bool = False,
    assignment_mode: str = "vbx_posterior",
) -> VBxClusterResult:
    """Cluster speaker embeddings with AHC + PLDA-VBx and assign chunk speakers.

    Supports both:
    - **Sub-window embeddings**: multiple rows in ``embeddings`` share the same
      ``entity_ids[i]`` (one entity per ``(chunk_idx, local_speaker)``). AHC and
      PLDA-VBx run across all sub-window embeddings, producing clean global
      centroids, and each entity is assigned to its best global speaker.
    - **Single embedding per entity**: ``entity_ids=None`` treats each row as
      its own entity.

    Args:
        embeddings: ``(N, D)`` raw 256-dim WeSpeaker x-vectors.
        plda: Loaded :class:`PLDATransform`.
        entity_ids: Optional length-``N`` array mapping each embedding row to an
            entity index in ``0..M-1``.
        entity_chunk_ids: Optional length-``M`` array giving the chunk index of
            each entity. Used for per-chunk Hungarian ``constrained_assignment``
            so two distinct local speakers within the same chunk are not mapped
            to the same global cluster when enough global clusters exist.
        ahc_threshold: Euclidean distance threshold for centroid-linkage AHC on
            unit-normalized x-vectors.
        fa: VBx acoustic scaling parameter ``Fa``.
        fb: VBx speaker regularization parameter ``Fb``.
        max_iters: Maximum VBx iterations.
        init_smoothing: Softmax temperature for AHC -> VBx initialization.
        min_cluster_weight: Minimum VBx prior weight ``pi`` to retain a cluster.
        num_speakers: Exact global speaker count constraint (optional).
        min_speakers: Minimum global speaker count constraint (optional).
        max_speakers: Maximum global speaker count constraint (optional).
        constrained_assignment: Enforce 1-to-1 per-chunk Hungarian assignment
            when ``num_clusters >= local_speakers_in_chunk`` (with automatic
            nearest-centroid fallback for overflow speakers).
        assignment_mode: Either ``"centroid_cosine"`` (cosine similarity between
            each entity's mean x-vector and global VBx centroids, matching
            ``pyannote/speaker-diarization-community-1``) or ``"vbx_posterior"``
            (mean VBx responsibility ``gamma`` over each entity's windows).

    Returns:
        :class:`VBxClusterResult` containing global centroids and per-entity IDs.
    """
    fcluster, linkage, _, linear_sum_assignment, cdist, _, _ = _import_scipy()
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty 2D embeddings array, got shape {emb.shape}."
        )

    num_obs, dim = emb.shape
    if entity_ids is None:
        ent_ids = np.arange(num_obs, dtype=np.int64)
        num_entities = num_obs
    else:
        ent_ids = np.asarray(entity_ids, dtype=np.int64)
        if len(ent_ids) != num_obs:
            raise ValueError(
                f"entity_ids length ({len(ent_ids)}) must match embeddings rows ({num_obs})."
            )
        num_entities = int(ent_ids.max()) + 1

    # Compute mean raw embedding per entity (for final centroid cosine assignment)
    entity_embs = np.zeros((num_entities, dim), dtype=np.float64)
    entity_counts = np.zeros((num_entities,), dtype=np.int64)
    for idx in range(num_obs):
        eid = int(ent_ids[idx])
        entity_embs[eid] += emb[idx]
        entity_counts[eid] += 1
    valid_entities = entity_counts > 0
    entity_embs[valid_entities] /= entity_counts[valid_entities, np.newaxis]

    target_k, min_k, max_k = _resolve_cluster_bounds(
        num_obs,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    if num_obs < 2 or max_k < 2:
        centroid = emb.mean(axis=0, keepdims=True)
        return VBxClusterResult(
            num_clusters=1,
            centroids=centroid,
            entity_labels=np.zeros((num_entities,), dtype=np.int64),
            entity_scores=np.ones((num_entities, 1), dtype=np.float64),
            ahc_num_clusters=1,
            vbx_num_clusters=1,
        )

    # Stage 1: AHC (centroid linkage + Euclidean distance on unit-normalized x-vectors)
    emb_norm = l2_normalize(emb)
    dendrogram = linkage(emb_norm, method="centroid", metric="euclidean")
    ahc_clusters = fcluster(dendrogram, float(ahc_threshold), criterion="distance") - 1
    _, ahc_clusters = np.unique(ahc_clusters, return_inverse=True)
    ahc_num_clusters = int(ahc_clusters.max()) + 1

    # Stage 2: PLDA projection + VBx iterative clustering
    plda_features = plda(emb)
    gamma, pi, _elbo = vbx_cluster(
        plda_features,
        plda.phi,
        ahc_init=ahc_clusters,
        fa=fa,
        fb=fb,
        max_iters=max_iters,
        init_smoothing=init_smoothing,
    )

    active_mask = pi > float(min_cluster_weight)
    if not np.any(active_mask):
        active_mask = np.zeros_like(pi, dtype=bool)
        active_mask[int(np.argmax(pi))] = True

    weights = gamma[:, active_mask]  # (N, K_vbx)
    weight_sums = np.maximum(weights.sum(axis=0, keepdims=True).T, 1e-12)
    centroids = (weights.T @ emb) / weight_sums  # (K_vbx, D)
    vbx_num_clusters = int(centroids.shape[0])

    # Optional speaker-count clamping (matches pyannote VBxClustering fallback)
    forced_k: int | None = target_k
    if forced_k is None:
        if vbx_num_clusters < min_k:
            forced_k = min_k
        elif vbx_num_clusters > max_k:
            forced_k = max_k

    use_constrained = bool(constrained_assignment)
    reclustered = False
    if forced_k is not None and forced_k != vbx_num_clusters:
        reclustered = True
        use_constrained = False
        km_labels = _spherical_kmeans(emb_norm, forced_k)
        centroids = np.vstack(
            [emb[km_labels == k].mean(axis=0) for k in range(int(km_labels.max()) + 1)]
        )

    num_clusters = int(centroids.shape[0])

    # Compute entity -> global cluster affinity scores
    if assignment_mode == "vbx_posterior" and not reclustered:
        scores = np.zeros((num_entities, num_clusters), dtype=np.float64)
        for idx in range(num_obs):
            scores[int(ent_ids[idx])] += weights[idx]
        scores[valid_entities] /= entity_counts[valid_entities, np.newaxis]
    else:
        # Cosine similarity (2 - cosine_distance, matching pyannote soft_clusters)
        dist = cdist(entity_embs, centroids, metric="cosine")
        dist = np.nan_to_num(dist, nan=2.0, posinf=2.0, neginf=0.0)
        scores = 2.0 - dist

    # Assign each entity to a global cluster
    if use_constrained and entity_chunk_ids is not None:
        chunk_arr = np.asarray(entity_chunk_ids, dtype=np.int64)
        entity_labels = np.full((num_entities,), -1, dtype=np.int64)
        for cid in np.unique(chunk_arr):
            e_indices = np.where(chunk_arr == cid)[0]
            sub_scores = scores[e_indices]
            row_ind, col_ind = linear_sum_assignment(sub_scores, maximize=True)
            for r, c in zip(row_ind, col_ind):
                entity_labels[e_indices[r]] = int(c)
            # Overflow fallback when a chunk has more local speakers than global clusters
            for r_idx, eid in enumerate(e_indices):
                if entity_labels[eid] < 0:
                    entity_labels[eid] = int(np.argmax(sub_scores[r_idx]))
    else:
        entity_labels = np.argmax(scores, axis=1).astype(np.int64)

    return VBxClusterResult(
        num_clusters=num_clusters,
        centroids=centroids,
        entity_labels=entity_labels,
        entity_scores=scores,
        ahc_num_clusters=ahc_num_clusters,
        vbx_num_clusters=vbx_num_clusters,
    )
