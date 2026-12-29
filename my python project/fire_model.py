from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

FuelMap = NDArray[np.uint8]
FireState = NDArray[np.uint8]

EMPTY = np.uint8(0)
UNBURNED = np.uint8(1)
BURNING = np.uint8(2)
BURNED = np.uint8(3)

_WIND_VECTORS = {
    "N": (-1.0, 0.0),
    "NE": (-math.sqrt(0.5), math.sqrt(0.5)),
    "E": (0.0, 1.0),
    "SE": (math.sqrt(0.5), math.sqrt(0.5)),
    "S": (1.0, 0.0),
    "SW": (math.sqrt(0.5), -math.sqrt(0.5)),
    "W": (0.0, -1.0),
    "NW": (-math.sqrt(0.5), -math.sqrt(0.5)),
}

_FUEL_COLORS = np.array(
    [
        [38, 48, 57],
        [174, 202, 112],
        [104, 166, 83],
        [48, 120, 58],
    ],
    dtype=np.uint8,
)


def segment_vegetation(
    image_rgb: NDArray[np.uint8],
    n_clusters: int = 5,
    vegetation_threshold: float = 0.035,
    random_state: int = 42,
) -> FuelMap:
    """Cluster RGB colors and map green-dominant clusters to fuel classes 1–3."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image_rgb must be an H×W×3 uint8 RGB image.")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image_rgb must not be empty.")
    if not 2 <= n_clusters <= 8:
        raise ValueError("n_clusters must be between 2 and 8.")
    if not -1.0 <= vegetation_threshold <= 1.0:
        raise ValueError("vegetation_threshold must be between -1 and 1.")

    pixels = image.reshape(-1, 3).astype(np.float32) / 255.0
    rng = np.random.default_rng(random_state)
    sample_size = min(20_000, len(pixels))
    sample_indices = rng.choice(len(pixels), size=sample_size, replace=False)
    sample_colors, sample_counts = np.unique(
        pixels[sample_indices], axis=0, return_counts=True
    )
    cluster_count = min(n_clusters, len(sample_colors))

    if cluster_count == 1:
        labels = np.zeros(len(pixels), dtype=np.int32)
        centers = sample_colors
    else:
        model = KMeans(
            n_clusters=cluster_count,
            n_init=5,
            random_state=random_state,
        )
        model.fit(sample_colors, sample_weight=sample_counts)
        labels = model.predict(pixels)
        centers = model.cluster_centers_

    green_dominance = centers[:, 1] - np.maximum(centers[:, 0], centers[:, 2])
    vegetation_clusters = np.flatnonzero(green_dominance >= vegetation_threshold)
    fuel_by_cluster = np.zeros(len(centers), dtype=np.uint8)

    if len(vegetation_clusters) == 1:
        fuel_by_cluster[vegetation_clusters[0]] = 2
    elif len(vegetation_clusters) > 1:
        ranked_clusters = vegetation_clusters[
            np.argsort(green_dominance[vegetation_clusters])
        ]
        for rank, cluster in enumerate(ranked_clusters):
            fuel_by_cluster[cluster] = 1 + round(
                2 * rank / (len(ranked_clusters) - 1)
            )

    fuel = fuel_by_cluster[labels].reshape(image.shape[:2])

    # A cluster can mix colors, so also reject non-vegetation pixel by pixel.
    red, green, blue = (image[..., i].astype(np.int16) for i in range(3))
    water = blue > green
    burnt = (image.max(axis=2) < 110) & (red >= green)
    fuel[water | burnt] = 0
    return fuel


def create_demo_image(height: int = 180, width: int = 240) -> NDArray[np.uint8]:
    """Create a small synthetic landscape so the dashboard works without uploads."""
    if height < 8 or width < 8:
        raise ValueError("The demo image must be at least 8×8 pixels.")

    rng = np.random.default_rng(7)
    rows, columns = np.indices((height, width))
    colors = np.empty((height, width, 3), dtype=np.int16)
    colors[:] = (43, 112, 52)

    dry_grass = (rows > height * 0.58) | (
        (columns > width * 0.68) & (rows > height * 0.28)
    )
    colors[dry_grass] = (157, 145, 83)

    water = (
        ((columns - width * 0.16) / (width * 0.13)) ** 2
        + ((rows - height * 0.22) / (height * 0.12)) ** 2
        < 1
    )
    colors[water] = (45, 105, 150)

    road = np.abs(rows - (height * 0.42 + columns * 0.16)) < max(2, height * 0.012)
    colors[road] = (178, 169, 148)

    forest_patch = (
        ((columns - width * 0.39) / (width * 0.19)) ** 2
        + ((rows - height * 0.39) / (height * 0.23)) ** 2
        < 1
    )
    colors[forest_patch] = (27, 91, 39)

    noise = rng.normal(0, 8, size=colors.shape)
    return np.clip(colors + noise, 0, 255).astype(np.uint8)


def fuel_map_rgb(fuel_map: FuelMap) -> NDArray[np.uint8]:
    """Convert fuel classes 0–3 to an RGB visualization."""
    fuel = _validate_fuel_map(fuel_map)
    return _FUEL_COLORS[fuel]


def initialize_fire(
    fuel_map: FuelMap, ignition: tuple[int, int] | None = None
) -> FireState:
    """Place one burning cell at the requested point or nearest burnable cell."""
    fuel = _validate_fuel_map(fuel_map)
    burnable = np.argwhere(fuel > 0)
    if len(burnable) == 0:
        raise ValueError("The fuel map contains no burnable vegetation.")

    if ignition is None:
        target = np.array(fuel.shape, dtype=np.float64) / 2
    else:
        row, column = ignition
        if not (0 <= row < fuel.shape[0] and 0 <= column < fuel.shape[1]):
            raise ValueError("The ignition point must be inside the fuel map.")
        target = np.array((row, column), dtype=np.float64)

    distances = np.sum((burnable - target) ** 2, axis=1)
    row, column = burnable[int(np.argmin(distances))]
    state = np.where(fuel > 0, UNBURNED, EMPTY).astype(np.uint8)
    state[row, column] = BURNING
    return state


def step_fire(
    state: FireState,
    fuel_map: FuelMap,
    *,
    spread_probability: float,
    wind_direction: str,
    wind_strength: float,
    moisture: float,
    rng: np.random.Generator,
) -> FireState:
    """Advance the cellular automaton by one time step."""
    fuel = _validate_fuel_map(fuel_map)
    fire = np.asarray(state)
    if fire.shape != fuel.shape or not np.isin(fire, (EMPTY, UNBURNED, BURNING, BURNED)).all():
        raise ValueError("state must match the fuel map and contain valid fire states.")
    if not 0.0 <= spread_probability <= 1.0:
        raise ValueError("spread_probability must be between 0 and 1.")
    if not 0.0 <= wind_strength <= 1.0:
        raise ValueError("wind_strength must be between 0 and 1.")
    if not 0.0 <= moisture <= 1.0:
        raise ValueError("moisture must be between 0 and 1.")
    if wind_direction != "Calm" and wind_direction not in _WIND_VECTORS:
        raise ValueError("wind_direction must be Calm or a compass direction.")

    burning = fire == BURNING
    candidates = (fire == UNBURNED) & (fuel > 0)
    no_ignition_probability = np.ones(fuel.shape, dtype=np.float64)
    padded_burning = np.pad(burning, 1, mode="constant")

    wind_vector = _WIND_VECTORS.get(wind_direction, (0.0, 0.0))
    moisture_factor = 1.0 - 0.7 * moisture

    for row_offset in (-1, 0, 1):
        for column_offset in (-1, 0, 1):
            if row_offset == 0 and column_offset == 0:
                continue
            sources = padded_burning[
                1 - row_offset : fuel.shape[0] + 1 - row_offset,
                1 - column_offset : fuel.shape[1] + 1 - column_offset,
            ]
            direction_length = math.hypot(row_offset, column_offset)
            alignment = (
                row_offset * wind_vector[0] + column_offset * wind_vector[1]
            ) / direction_length
            wind_factor = 1.0 + wind_strength * max(0.0, alignment)
            fuel_factor = 0.65 + 0.35 * fuel.astype(np.float64) / 3.0
            probability = np.clip(
                spread_probability * wind_factor * fuel_factor * moisture_factor,
                0.0,
                1.0,
            )
            no_ignition_probability *= np.where(sources, 1.0 - probability, 1.0)

    ignited = candidates & (rng.random(fuel.shape) >= no_ignition_probability)
    next_state = fire.astype(np.uint8, copy=True)
    next_state[burning] = BURNED
    next_state[ignited] = BURNING
    return next_state


def simulate_fire(
    fuel_map: FuelMap,
    *,
    max_steps: int = 60,
    spread_probability: float = 0.45,
    wind_direction: str = "Calm",
    wind_strength: float = 0.0,
    moisture: float = 0.2,
    ignition: tuple[int, int] | None = None,
    seed: int = 42,
) -> list[FireState]:
    """Return the initial state and each subsequent state until the fire stops."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    fuel = _validate_fuel_map(fuel_map)
    rng = np.random.default_rng(seed)
    state = initialize_fire(fuel, ignition)
    frames = [state]

    for _ in range(max_steps):
        state = step_fire(
            state,
            fuel,
            spread_probability=spread_probability,
            wind_direction=wind_direction,
            wind_strength=wind_strength,
            moisture=moisture,
            rng=rng,
        )
        frames.append(state)
        if not np.any(state == BURNING):
            break

    return frames


def simulation_frame_rgb(
    state: FireState, fuel_map: FuelMap
) -> NDArray[np.uint8]:
    """Render a fire state over the fuel map using distinct status colors."""
    fuel = _validate_fuel_map(fuel_map)
    fire = np.asarray(state)
    if fire.shape != fuel.shape:
        raise ValueError("state and fuel_map must have the same shape.")

    image = fuel_map_rgb(fuel)
    image[fire == EMPTY] = (38, 48, 57)
    image[fire == BURNED] = (72, 67, 63)
    image[fire == BURNING] = (255, 91, 41)
    return image


def _validate_fuel_map(fuel_map: FuelMap) -> FuelMap:
    fuel = np.asarray(fuel_map)
    if fuel.ndim != 2 or not np.issubdtype(fuel.dtype, np.integer):
        raise ValueError("fuel_map must be a 2D integer array.")
    if fuel.size == 0 or np.any((fuel < 0) | (fuel > 3)):
        raise ValueError("fuel_map values must be between 0 and 3.")
    return fuel.astype(np.uint8, copy=False)