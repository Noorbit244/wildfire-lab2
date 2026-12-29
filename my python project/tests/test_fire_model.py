import unittest

import numpy as np

from fire_model import (
    BURNED,
    BURNING,
    EMPTY,
    UNBURNED,
    initialize_fire,
    segment_vegetation,
    simulate_fire,
    step_fire,
)


class FireModelTests(unittest.TestCase):
    def test_segmentation_marks_green_and_excludes_blue(self) -> None:
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[:, :4] = (28, 132, 38)
        image[:, 4:] = (35, 92, 155)

        fuel = segment_vegetation(image, n_clusters=2)

        self.assertTrue(np.all(fuel[:, :4] > 0))
        self.assertTrue(np.all(fuel[:, 4:] == 0))

    def test_simulation_is_repeatable_and_keeps_edges_bounded(self) -> None:
        fuel = np.full((7, 7), 3, dtype=np.uint8)
        first = simulate_fire(
            fuel,
            max_steps=3,
            spread_probability=1.0,
            wind_direction="Calm",
            wind_strength=0.0,
            moisture=0.0,
            ignition=(0, 0),
            seed=12,
        )
        second = simulate_fire(
            fuel,
            max_steps=3,
            spread_probability=1.0,
            wind_direction="Calm",
            wind_strength=0.0,
            moisture=0.0,
            ignition=(0, 0),
            seed=12,
        )

        self.assertEqual(len(first), len(second))
        for first_frame, second_frame in zip(first, second):
            np.testing.assert_array_equal(first_frame, second_frame)
        self.assertEqual(first[0][0, 0], BURNING)
        self.assertEqual(first[1][0, 0], BURNED)
        self.assertEqual(first[1][0, 1], BURNING)
        self.assertEqual(first[1][6, 6], UNBURNED)

    def test_fire_does_not_spread_into_nonfuel(self) -> None:
        fuel = np.zeros((5, 5), dtype=np.uint8)
        fuel[2, 2] = 3
        state = initialize_fire(fuel, (2, 2))

        next_state = step_fire(
            state,
            fuel,
            spread_probability=1.0,
            wind_direction="Calm",
            wind_strength=0.0,
            moisture=0.0,
            rng=np.random.default_rng(0),
        )

        self.assertEqual(next_state[2, 2], BURNED)
        self.assertEqual(np.count_nonzero(next_state == EMPTY), 24)
        self.assertEqual(np.count_nonzero(next_state == BURNING), 0)


if __name__ == "__main__":
    unittest.main()
