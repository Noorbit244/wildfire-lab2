from __future__ import annotations

from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from fire_model import (
    BURNED,
    BURNING,
    UNBURNED,
    create_demo_image,
    fuel_map_rgb,
    segment_vegetation,
    simulate_fire,
    simulation_frame_rgb,
)


st.set_page_config(
    page_title="Wildfire Spread Lab",
    page_icon="🔥",
    layout="wide",
)


def wind_animation_html(direction: str, strength: float) -> str:
    bearings = {
        "N": -90,
        "NE": -45,
        "E": 0,
        "SE": 45,
        "S": 90,
        "SW": 135,
        "W": 180,
        "NW": -135,
    }
    is_calm = direction == "Calm" or strength == 0
    bearing = bearings.get(direction, 0)
    duration = 2.4 - 1.7 * strength if not is_calm else 2.4
    opacity = 0.25 + 0.65 * strength if not is_calm else 0.25
    label = (
        "Calm air · no directional flow"
        if direction == "Calm"
        else f"No wind · {direction} selected"
        if strength == 0
        else f"Flowing {direction} · strength {strength:.1f}"
    )
    description = (
        "Calm air with no directional wind flow."
        if is_calm
        else f"Wind flowing toward {direction} at strength {strength:.1f}."
    )
    calm_class = " calm" if is_calm else ""

    return f"""
    <style>
      .fire-wind-animation {{
        --wind-duration: {duration:.2f}s;
        --wind-opacity: {opacity:.2f};
        overflow: hidden;
        padding: 14px 18px 10px;
        border: 1px solid rgba(120, 180, 210, 0.2);
        border-radius: 14px;
        background:
          radial-gradient(ellipse at 50% 50%, rgba(32, 113, 150, 0.16), transparent 68%),
          linear-gradient(135deg, rgba(21, 33, 42, 0.92), rgba(15, 23, 31, 0.82));
        color: #dcecf4;
        font-family: inherit;
      }}

      .fire-wind-heading {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 4px;
        font-size: 0.9rem;
      }}

      .fire-wind-heading strong {{
        color: #8bdcff;
        font-weight: 650;
      }}

      .fire-wind-stage {{
        position: relative;
        height: 140px;
        overflow: hidden;
      }}

      .fire-wind-vector {{
        position: absolute;
        inset: 14px 20px;
        display: flex;
        flex-direction: column;
        justify-content: space-evenly;
        transform: rotate({bearing}deg);
      }}

      .fire-wind-lane {{
        position: relative;
        width: 100%;
        height: 2px;
        background: rgba(130, 195, 220, 0.14);
      }}

      .fire-wind-lane::before {{
        position: absolute;
        inset: -2px 0;
        background:
          radial-gradient(circle, #73d9ff 0 1.5px, transparent 1.8px)
          left center / 28px 6px repeat-x;
        content: "";
        opacity: var(--wind-opacity);
        animation: fire-wind-flow var(--wind-duration) linear infinite;
      }}

      .fire-wind-lane::after {{
        position: absolute;
        top: -4px;
        right: 0;
        width: 0;
        height: 0;
        border-top: 5px solid transparent;
        border-bottom: 5px solid transparent;
        border-left: 9px solid rgba(115, 217, 255, 0.75);
        content: "";
      }}

      .fire-wind-lane:nth-child(2)::before {{
        animation-delay: -0.55s;
      }}

      .fire-wind-lane:nth-child(3)::before {{
        animation-delay: -1.1s;
      }}

      .fire-wind-animation.calm .fire-wind-lane {{
        background: rgba(130, 195, 220, 0.08);
      }}

      .fire-wind-animation.calm .fire-wind-lane::before {{
        animation: none;
        opacity: 0.18;
      }}

      .fire-wind-animation.calm .fire-wind-lane::after {{
        display: none;
      }}

      @keyframes fire-wind-flow {{
        to {{ background-position: 28px center; }}
      }}

      @media (prefers-reduced-motion: reduce) {{
        .fire-wind-lane::before {{
          animation: none !important;
          opacity: 0.65;
        }}
      }}
    </style>
    <div class="fire-wind-animation{calm_class}" role="img" aria-label="{description}">
      <div class="fire-wind-heading">
        <span>Wind field</span>
        <strong>{label}</strong>
      </div>
      <div class="fire-wind-stage">
        <div class="fire-wind-vector">
          <div class="fire-wind-lane"></div>
          <div class="fire-wind-lane"></div>
          <div class="fire-wind-lane"></div>
        </div>
      </div>
    </div>
    """


def presentation_motion_html() -> str:
    return """
    <style>
      @keyframes wildfire-panel-enter {
        from {
          opacity: 0;
          transform: translateY(12px);
        }
        to {
          opacity: 1;
          transform: translateY(0);
        }
      }

      .st-key-presentation_hero,
      .st-key-model_caution,
      .st-key-fuel_map_section,
      .st-key-wind_section,
      .st-key-simulation_section,
      .st-key-image_upload_panel,
      .st-key-fuel_parameters_panel,
      .st-key-fire_conditions_panel,
      .st-key-source_image_panel,
      .st-key-fuel_class_panel {
        animation: wildfire-panel-enter 650ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
      }

      .st-key-model_caution,
      .st-key-image_upload_panel {
        animation-delay: 70ms;
      }

      .st-key-fuel_map_section,
      .st-key-fuel_parameters_panel,
      .st-key-source_image_panel {
        animation-delay: 130ms;
      }

      .st-key-wind_section,
      .st-key-fire_conditions_panel,
      .st-key-fuel_class_panel {
        animation-delay: 190ms;
      }

      .st-key-simulation_section {
        animation-delay: 250ms;
      }

      .st-key-source_image_panel img,
      .st-key-fuel_class_panel img {
        transform-origin: center;
        transition: transform 260ms cubic-bezier(0.2, 0.8, 0.2, 1);
      }

      .st-key-simulation_controls_panel button {
        transition: transform 180ms ease;
      }

      @media (hover: hover) and (prefers-reduced-motion: no-preference) {
        .st-key-source_image_panel img:hover,
        .st-key-fuel_class_panel img:hover {
          transform: scale(1.008);
        }

        .st-key-simulation_controls_panel button:hover {
          transform: translateY(-1px);
        }
      }

      @media (prefers-reduced-motion: reduce) {
        .st-key-presentation_hero,
        .st-key-model_caution,
        .st-key-fuel_map_section,
        .st-key-wind_section,
        .st-key-simulation_section,
        .st-key-image_upload_panel,
        .st-key-fuel_parameters_panel,
        .st-key-fire_conditions_panel,
        .st-key-source_image_panel,
        .st-key-fuel_class_panel {
          animation: none;
        }

        .st-key-source_image_panel img,
        .st-key-fuel_class_panel img,
        .st-key-simulation_controls_panel button {
          transition: none;
        }
      }
    </style>
    """


st.session_state.setdefault("simulation_started", False)
st.session_state.setdefault("simulation_playing", False)
st.session_state.setdefault("simulation_frame_index", 0)

st.html(presentation_motion_html(), width="stretch")
with st.container(key="presentation_hero"):
    st.title("Wildfire Spread Lab")
    st.markdown(
        "Turn an RGB image into an approximate vegetation fuel map, then explore "
        "how wind, fuel, and moisture affect a cellular-automaton fire simulation."
    )
with st.container(key="model_caution"):
    st.info(
        "This is an educational model, not an operational forecast. RGB color "
        "segmentation cannot reliably identify real vegetation or fire behavior."
    )

with st.sidebar:
    with st.container(key="image_upload_panel"):
        st.header("1 · Choose an image")
        uploaded_file = st.file_uploader(
            "Upload a satellite or aerial image",
            type=("png", "jpg", "jpeg", "tif", "tiff"),
        )
        st.caption("No image? The built-in synthetic landscape is ready to explore.")

    with st.container(key="fuel_parameters_panel"):
        st.header("2 · Build the fuel map")
        cluster_count = st.slider("K-means color clusters", 2, 8, 5)
        green_threshold = st.slider(
            "Minimum green dominance",
            min_value=0.0,
            max_value=0.25,
            value=0.035,
            step=0.005,
            help="Higher values classify fewer colors as vegetation.",
        )

if uploaded_file is None:
    image_array = create_demo_image()
    image_source = "Built-in synthetic landscape"
else:
    try:
        with Image.open(BytesIO(uploaded_file.getvalue())) as uploaded_image:
            uploaded_image = uploaded_image.convert("RGB")
            uploaded_image.thumbnail((480, 480))
            image_array = np.asarray(uploaded_image, dtype=np.uint8)
        image_source = uploaded_file.name
    except UnidentifiedImageError:
        st.error("That file could not be decoded as an image. Try a PNG or JPEG.")
        st.stop()

fuel_map = segment_vegetation(
    image_array,
    n_clusters=cluster_count,
    vegetation_threshold=green_threshold,
)
burnable_cells = int(np.count_nonzero(fuel_map))
total_cells = int(fuel_map.size)

with st.sidebar:
    with st.container(key="fire_conditions_panel"):
        st.header("3 · Fire conditions")
        spread_probability = st.slider(
            "Base spread probability", 0.05, 0.95, 0.45, step=0.05
        )
        wind_direction = st.selectbox(
            "Wind direction",
            ("Calm", "N", "NE", "E", "SE", "S", "SW", "W", "NW"),
            index=2,
        )
        wind_strength = st.slider("Wind strength", 0.0, 1.0, 0.5, step=0.1)
        moisture = st.slider("Fuel moisture", 0.0, 1.0, 0.2, step=0.05)
        max_steps = st.slider("Maximum simulation steps", 10, 120, 60, step=10)
        ignition_x = st.slider("Ignition point · left to right (%)", 0, 100, 50)
        ignition_y = st.slider("Ignition point · top to bottom (%)", 0, 100, 50)
        random_seed = st.number_input("Random seed", min_value=0, value=42, step=1)

with st.container(key="fuel_map_section"):
    st.caption(
        f"Image: **{image_source}** · Grid: **{image_array.shape[1]} × "
        f"{image_array.shape[0]}** cells · Estimated vegetation: "
        f"**{burnable_cells / total_cells:.1%}**"
    )

    st.subheader("From image to fuel map")
    image_column, fuel_column = st.columns(2)
    with image_column:
        with st.container(key="source_image_panel"):
            st.image(
                image_array,
                caption="Input RGB image",
                width="stretch",
                alt="Landscape image used as input to the wildfire model",
            )
    with fuel_column:
        with st.container(key="fuel_class_panel"):
            st.image(
                fuel_map_rgb(fuel_map),
                caption="Fuel classes: non-fuel, low, medium, high",
                width="stretch",
                alt="Vegetation fuel classes segmented from the landscape image",
            )

with st.container(key="wind_section"):
    st.subheader("Wind flow")
    st.html(wind_animation_html(wind_direction, wind_strength), width="stretch")

with st.container(key="simulation_section"):
    st.subheader("Run the fire simulation")

if burnable_cells == 0:
    st.warning(
        "No vegetation was detected. Lower the green-dominance threshold or "
        "try an image with more visible vegetation."
    )
    st.stop()

ignition = (
    round((ignition_y / 100) * (image_array.shape[0] - 1)),
    round((ignition_x / 100) * (image_array.shape[1] - 1)),
)
simulation_signature = (
    fuel_map.shape,
    hash(fuel_map.tobytes()),
    max_steps,
    spread_probability,
    wind_direction,
    wind_strength,
    moisture,
    ignition,
    int(random_seed),
)
if st.session_state.get("simulation_signature") != simulation_signature:
    st.session_state.simulation_signature = simulation_signature
    st.session_state.simulation_started = False
    st.session_state.simulation_playing = False
    st.session_state.simulation_frame_index = 0

frames = simulate_fire(
    fuel_map,
    max_steps=max_steps,
    spread_probability=spread_probability,
    wind_direction=wind_direction,
    wind_strength=wind_strength,
    moisture=moisture,
    ignition=ignition,
    seed=int(random_seed),
)

@st.fragment(run_every="500ms")
def simulation_player() -> None:
    if not st.session_state.simulation_started:
        idle_frame = simulation_frame_rgb(frames[0], fuel_map)
        st.caption("Ready to ignite · Start the simulation to watch the fire spread.")
        st.image(
            idle_frame,
            caption="Idle preview · Press Start simulation to watch the fire spread",
            width="stretch",
            alt="Fuel map showing the ignition point before the simulation starts",
        )
        if st.button(
            "Start simulation",
            type="primary",
            key="start_simulation",
        ):
            st.session_state.simulation_started = True
            st.session_state.simulation_playing = True
            st.session_state.simulation_frame_index = 0
        else:
            return

    with st.container(key="simulation_controls_panel"):
        controls = st.columns(3)
        if st.session_state.simulation_playing:
            if controls[0].button("Pause", key="pause_simulation"):
                st.session_state.simulation_playing = False
        elif controls[0].button("Resume", key="resume_simulation"):
            st.session_state.simulation_frame_index = st.session_state.get(
                "simulation_step",
                st.session_state.simulation_frame_index,
            )
            st.session_state.simulation_playing = True

        if controls[1].button("Restart", key="restart_simulation"):
            st.session_state.simulation_frame_index = 0
            st.session_state.simulation_playing = True

        frame_index = min(
            st.session_state.simulation_frame_index,
            len(frames) - 1,
        )
        if st.session_state.simulation_playing:
            st.session_state.simulation_step = frame_index

        frame_index = st.slider(
            "Simulation step",
            min_value=0,
            max_value=len(frames) - 1,
            key="simulation_step",
            disabled=st.session_state.simulation_playing,
        )
        st.session_state.simulation_frame_index = frame_index

    frame = frames[frame_index]
    burned_cells = int(np.count_nonzero(frame == BURNED))
    burning_cells = int(np.count_nonzero(frame == BURNING))
    unburned_fuel = int(np.count_nonzero(frame == UNBURNED))
    burned_fraction = burned_cells / burnable_cells

    with st.container(key="simulation_metrics_panel"):
        metric_columns = st.columns(4)
        metric_columns[0].metric("Burned fuel", f"{burned_fraction:.1%}")
        metric_columns[1].metric("Burning cells", f"{burning_cells:,}")
        metric_columns[2].metric("Unburned fuel", f"{unburned_fuel:,}")
        metric_columns[3].metric("Steps completed", str(frame_index))

    with st.container(key="simulation_frame_panel"):
        st.image(
            simulation_frame_rgb(frame, fuel_map),
            caption=(
                f"{'Running' if st.session_state.simulation_playing else 'Paused'} · "
                f"Step {frame_index} of {len(frames) - 1} · "
                "Ignition snaps to the nearest vegetation cell"
            ),
            width="stretch",
            alt=f"Fire simulation at step {frame_index} of {len(frames) - 1}",
        )

    if st.session_state.simulation_playing:
        if frame_index + 1 < len(frames):
            st.session_state.simulation_frame_index = frame_index + 1
        else:
            st.session_state.simulation_playing = False


simulation_player()