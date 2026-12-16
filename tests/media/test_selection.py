from h2r_bench.media.selection import median_seed


def test_median_seed_is_the_upper_middle_with_ties_by_seed_and_missing_as_zero():
    assert median_seed({seed: float(seed) for seed in range(10)}) == 5  # sixth smallest of ten
    assert median_seed({0: 3.0, 1: 1.0, 2: 2.0}) == 2
    assert median_seed({0: 5.0, 1: None, 2: 5.0, 3: 5.0}) == 2  # order: 1 (0), 0, 2, 3
