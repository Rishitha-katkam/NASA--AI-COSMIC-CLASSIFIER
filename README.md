# Exoplanet Screening Explorer

## Research question
How do known exoplanets compare when screened with transparent habitability-related parameters?

## Data sources
NASA Exoplanet Archive, Planetary Systems Composite Parameters (`pscomppars`), through TAP: https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html

## Methods
Equilibrium temperature = 278.5 K × (1−albedo)^¼ × L^¼ / √a, with full heat redistribution. Score: radius 0.5 to 1.6 Earth (40), flux 0.35 to 1.7 Earth (40), star 3900 to 6300 K (20). Missing values earn no points, so check `rules_with_data`.

## Results
*Not yet run on real data. Add your plots and findings here after you run it.*

## Limitations
- The score is not a habitability probability.
- Composite rows can combine different publications.
- Detection methods favour large, close-in planets.

## How to run
From this folder, after `pip install -r ../requirements.txt`:

`python fetch.py` then `streamlit run app.py`

## Acknowledgements
This research uses the NASA Exoplanet Archive, operated by Caltech under contract with NASA.
Record the dataset version and your access date, and follow the archive's current citation instructions.
