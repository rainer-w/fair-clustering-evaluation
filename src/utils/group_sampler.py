
import numpy as np
import pandas as pd


def sample_group_distribution(
    sensitive,
    distribution=None,
    n_samples=None,
    random_state=42,
    group_order=None,
):
    """
    Sample row indices, optionally controlling the sensitive-group distribution.

    Parameters
    ----------
    sensitive : pandas.DataFrame or array-like, shape (n_samples, n_sensitive)
        Sensitive attributes. Each unique row defines a group.
    distribution : array-like of float or None, default=None
        Desired proportions for groups in group_order. If None, groups are
        sampled according to their natural distribution.
    n_samples : int or None, default=None
        Requested sample size. If None and distribution is specified, return
        the largest feasible sample with the requested group proportions.
        If both n_samples and distribution are None, return all rows.
    random_state : int, default=42
        Seed for reproducible sampling.
    group_order : sequence of tuples or None, default=None
        Explicit ordering of groups corresponding to distribution entries.
        If omitted, observed groups are sorted deterministically.

    Returns
    -------
    indices : numpy.ndarray
        Selected row indices, shuffled into random order.
    sampling_info : dict
        Metadata describing the sample and observed group counts.

    Notes
    -----
    Sampling is without replacement. When a distribution is supplied,
    group counts are allocated using the largest-remainder method.
    If a requested sample size cannot be satisfied given the available
    group counts, a ValueError is raised.
    """
    if isinstance(sensitive, pd.DataFrame):
        sensitive_array = sensitive.to_numpy()
    elif isinstance(sensitive, pd.Series):
        sensitive_array = sensitive.to_numpy().reshape(-1, 1)
    else:
        sensitive_array = np.asarray(sensitive)

    if sensitive_array.ndim == 1:
        sensitive_array = sensitive_array.reshape(-1, 1)

    if sensitive_array.ndim != 2:
        raise ValueError("sensitive must be a 1D or 2D array-like object.")

    n_total = sensitive_array.shape[0]

    if n_total == 0:
        raise ValueError("Cannot sample from an empty dataset.")

    if pd.isna(sensitive_array).any():
        raise ValueError("Sensitive attributes must not contain missing values.")

    if n_samples is not None:
        if isinstance(n_samples, bool) or not isinstance(
            n_samples, (int, np.integer)
        ):
            raise ValueError("n_samples must be a positive integer or None.")
        if not 1 <= n_samples <= n_total:
            raise ValueError(
                f"n_samples must be between 1 and {n_total}; got {n_samples}."
            )

    rng = np.random.default_rng(random_state)

    # Represent each row as an intersectional group tuple.
    row_groups = [tuple(row) for row in sensitive_array.tolist()]
    group_counts = {}
    for group in row_groups:
        group_counts[group] = group_counts.get(group, 0) + 1

    if group_order is None:
        try:
            groups = sorted(group_counts)
        except TypeError:
            groups = sorted(group_counts, key=repr)
    else:
        groups = [tuple(group) for group in group_order]

        if len(groups) != len(set(groups)):
            raise ValueError("group_order contains duplicate groups.")

        missing_groups = set(groups) - set(group_counts)
        if missing_groups:
            raise ValueError(
                f"group_order contains groups absent from the data: "
                f"{missing_groups}"
            )

        unspecified_groups = set(group_counts) - set(groups)
        if distribution is not None and unspecified_groups:
            raise ValueError(
                "group_order must include every observed group when "
                "distribution is specified. Missing groups: "
                f"{unspecified_groups}"
            )

    original_counts = {group: group_counts[group] for group in groups}

    # No distribution: retain the natural group distribution.
    if distribution is None:
        if n_samples is None:
            indices = np.arange(n_total)
        else:
            indices = rng.choice(n_total, size=n_samples, replace=False)

        indices = rng.permutation(indices)

        sampled_groups = [row_groups[i] for i in indices]
        sampled_counts = {
            group: sampled_groups.count(group) for group in groups
        }

        return indices, {
            "group_order": groups,
            "original_counts": original_counts,
            "sampled_counts": sampled_counts,
            "sample_size": len(indices),
            "random_state": random_state,
        }

    # Validate and normalize the desired distribution.
    probabilities = np.asarray(distribution, dtype=float)

    if probabilities.ndim != 1 or len(probabilities) != len(groups):
        raise ValueError(
            "distribution must contain one proportion for each group in "
            f"group_order (expected {len(groups)}, got {len(probabilities)})."
        )

    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError(
            "distribution entries must be finite and non-negative."
        )

    probability_sum = probabilities.sum()
    if probability_sum <= 0:
        raise ValueError("distribution must have a positive sum.")

    probabilities = probabilities / probability_sum

    # Convert desired proportions into integer group counts.
    def allocate_counts(size):
        expected = probabilities * size
        counts = np.floor(expected).astype(int)
        remainder = size - counts.sum()

        # Largest-remainder allocation; ties follow group_order.
        fractional = expected - counts
        order = np.argsort(-fractional, kind="stable")
        counts[order[:remainder]] += 1

        return counts

    def feasible(size):
        allocated = allocate_counts(size)
        return all(
            allocated[i] <= group_counts[group]
            for i, group in enumerate(groups)
        )

    if n_samples is None:
        # Find the largest feasible sample size.
        positive = probabilities > 0
        upper_bound = min(
            int(np.floor(group_counts[group] / probabilities[i]))
            for i, group in enumerate(groups)
            if positive[i]
        )

        chosen_size = upper_bound
        while chosen_size > 0 and not feasible(chosen_size):
            chosen_size -= 1

        if chosen_size == 0:
            raise ValueError(
                "No non-empty sample can satisfy the requested distribution."
            )
    else:
        chosen_size = n_samples

        if not feasible(chosen_size):
            allocated = allocate_counts(chosen_size)
            required = {
                group: int(allocated[i])
                for i, group in enumerate(groups)
            }
            available = {
                group: group_counts[group]
                for group in groups
            }
            raise ValueError(
                f"Cannot sample {chosen_size} rows with the requested "
                f"distribution. Required counts: {required}; "
                f"available counts: {available}."
            )

    target_counts = allocate_counts(chosen_size)

    # Sample independently within each group.
    selected = []

    for i, group in enumerate(groups):
        count = int(target_counts[i])
        if count == 0:
            continue

        group_indices = np.fromiter(
            (j for j, value in enumerate(row_groups) if value == group),
            dtype=int,
        )
        selected.extend(
            rng.choice(group_indices, size=count, replace=False).tolist()
        )

    indices = rng.permutation(np.asarray(selected, dtype=int))

    sampled_counts = {
        group: int(target_counts[i])
        for i, group in enumerate(groups)
    }

    return indices, {
        "group_order": groups,
        "original_counts": original_counts,
        "sampled_counts": sampled_counts,
        "requested_distribution": probabilities.tolist(),
        "achieved_distribution": (
            target_counts / chosen_size
        ).tolist(),
        "sample_size": len(indices),
        "random_state": random_state,
    }
