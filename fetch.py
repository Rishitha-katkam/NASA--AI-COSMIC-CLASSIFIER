"""Download confirmed-planet composite parameters from the NASA Exoplanet Archive."""
from pathlib import Path
import requests

COLS = ("pl_name,hostname,disc_year,discoverymethod,pl_rade,pl_bmasse,pl_orbper,pl_orbsmax,"
        "pl_insol,pl_eqt,st_teff,st_lum,st_rad,sy_dist")
# pscomppars has one row per planet and no default_flag column.
r = requests.get("https://exoplanetarchive.ipac.caltech.edu/TAP/sync",
                 params={"query": f"select {COLS} from pscomppars", "format": "csv"}, timeout=120)
r.raise_for_status()
if not r.text.startswith("pl_name"):
    raise SystemExit("Unexpected response:\n" + r.text[:600])
out = Path(__file__).parent / "data" / "raw" / "planets.csv"
out.write_text(r.text)
print(f"Saved {len(r.text.splitlines()) - 1} planets to {out}")
