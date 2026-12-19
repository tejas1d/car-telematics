# Recording real trips with BeamNG.tech on the laptop

The cloud machine that built this repo can't run BeamNG.tech (it needs Windows and a GPU), so
every result in the README so far comes from the synthetic stand-in. These steps record real
simulator trips on the Lenovo LOQ. The trips use exactly the same format as the synthetic ones,
so every later stage runs on them unchanged.

## 1. Install BeamNG.tech

1. Download BeamNG.tech with the link from your licence email (the IIT Madras student account).
2. Extract it to a folder **with no spaces anywhere in the path**, for example
   `C:\BeamNG.tech.v0.40.0.0`. BeamNG's docs say it can crash without any error message if the
   path has spaces.
3. Start it once by hand (`Bin64\BeamNG.tech.x64.exe`) so it creates its user folder, then
   close it. Anything it asks you to accept on first start is yours to read and accept.
4. Note the version number in the folder name (0.40, 0.39, ...).

## 2. Match BeamNGpy to your BeamNG.tech version

BeamNGpy only works with its matching BeamNG.tech release:

| BeamNG.tech | BeamNGpy |
|---|---|
| 0.40 | 1.37 (what `requirements.txt` pins) |
| 0.39 | 1.36 |

For anything else, check the compatibility table at
https://documentation.beamng.com/api/beamngpy/latest/ and change the `beamngpy==` line in
`requirements.txt` to match, then `pip install -r requirements.txt`.

## 3. Set up the project

In PowerShell, from the repo folder:

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
copy .env.example .env
```

Open `.env` and set `BEAMNG_HOME` to the folder from step 1. Leave `BEAMNG_USER` empty unless
you moved the user folder; if you did, its path must have no spaces either.

## 4. Test drive (60 seconds)

```
python -m telematics.collect.beamng_collector --check
```

BeamNG.tech opens, loads West Coast USA and the AI drives for a minute. The first time, Windows
Firewall may ask whether BeamNG can use the network: allow it on private networks, because
BeamNGpy talks to the simulator over `localhost:25252`.

The check prints:

- a summary of every column (speed, rpm, gear, pedals, accelerations, damage). Speed should
  reach 15-30 m/s, rpm 800-6000, and gear should change.
- how BeamNG's own GForces sensor lines up with the accelerations the collector works out from
  velocity and heading. The collector uses the worked-out ones; this table is for your BUILD_LOG.
- which electrics keys your version reports. If `wheelspeed`, `rpm`, `gear` or
  `throttle_input` are missing, note it in BUILD_LOG.md and adjust `frame_to_row` in
  `src/telematics/collect/beamng_collector.py`.

## 5. Record 50+ labelled trips

```
python -m telematics.collect.beamng_collector --drivers 9 --trips 6 --duration 180
```

That's 9 personas (3 calm, 3 normal, 3 aggressive) × 6 trips = 54 trips of 3 minutes, about
3 hours if the laptop runs the simulation in real time. Trips are saved one by one in
`data/raw/beamng/telemetry/`, and `data/raw/beamng/trips.parquet` is rewritten after every
trip, so stopping half way loses nothing already recorded.

**Crash threshold.** A trip counts as a crash when BeamNG's damage value jumps by more than
`--crash-damage` (default 1000). During the check drive, note how big the damage value gets
from small scrapes and set the threshold above that.

## 6. Run the rest of the pipeline on real trips

```
python -m telematics.features.build --raw data/raw/beamng --out data/processed/beamng_trip_features.parquet
python -m telematics.features.chart --features data/processed/beamng_trip_features.parquet --level trip --tag beamng
```

The style separation chart (Stage 3) works with 54 trips. The risk model (Stage 4) needs
hundreds of drivers with crashes, so it keeps training on synthetic drivers until there are many
more real trips; you can still score real drivers with it and compare.

**Known gap:** BeamNG doesn't report the road's speed limit, so the speeding feature is empty
for real trips. The risk model handles the missing value, but speeding counts can't be compared.
