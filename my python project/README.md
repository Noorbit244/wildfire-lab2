# Wildfire Spread Lab

An interactive educational project that turns an RGB satellite or aerial image
into an approximate vegetation fuel map, then simulates fire spread with a
stochastic cellular automaton.

## What it does

- Upload a PNG, JPEG, or TIFF image, or use the built-in synthetic landscape.
- Try `sample_wildfire.png`, a synthetic aerial wildfire image included for upload testing.
- Group pixel colors with K-means and estimate vegetation from green dominance.
- Map vegetation clusters to low, medium, and high fuel classes.
- Simulate fire spread with adjustable ignition point, spread probability,
  wind direction and strength, fuel moisture, and random seed.
- Inspect each simulation step and compare it with the original fuel map.
- Follow restrained section, image, and control animations; motion settings
  honor the system's reduced-motion preference.

## Run locally

Use Python 3.10 or newer. From this folder, install the dependencies and start
the dashboard :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run project.py
```

Open the local URL printed by Streamlit. The app works with the demo landscape
without downloading any data.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Model notes and limitations

K-means groups similar RGB colors; it is not a trained vegetation classifier.
Green dominance is only a rough proxy, so shadows, season, soil, water, image
processing, and other land covers can lead to incorrect fuel classes. Real
satellite workflows should use georeferenced multispectral imagery and a
validated land-cover model.

The cellular automaton is a simplified, stochastic teaching model. Each
burning cell can ignite neighboring fuel cells; wind favors cells downwind,
moisture suppresses spread, and higher fuel classes are more flammable. It
does not account for terrain, real weather, fire-line physics, or suppression.
Do not use it for emergency response, safety decisions, or operational
predictions.
