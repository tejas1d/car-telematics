# Stage 6 design: dashboard

## Goal

Three views on real project data: a live pit wall, a driver report card and an insurer
portfolio view. The plan said that if time was short, it should be one simple Streamlit page;
it's one Streamlit app with the three views as tabs.

Run: `streamlit run src/telematics/dashboard/app.py`

## Views

**Live pit wall.** If TimescaleDB is running, shows the last 30 seconds from the database:
speed, rpm, gear, forward and sideways g, speed and rpm traces, and a g-g diagram (each dot is a
reading; the further from the centre, the harder the car is braking, accelerating or cornering),
plus the delay from reading to database. Without the database it replays a recorded trip with a
time slider, so it always works. Sensors that didn't send a value show a dash.

**Driver report card.** Pick a driver from the 100-driver pricing fleet: premium (and the
difference from the flat price), relative risk, chance of a crash in the next 6 trips, the label
from the data, the plain-language reasons, every feature next to the typical driver's value,
and their trips (the first 6 set the price).

**Insurer view.** The Stage 5 results: premiums collected, expected claims and loss ratio for
flat, behaviour and hand-made pricing, the adverse-selection result, premium vs fair premium for
each driver (log scale), and the fairness table by group.

Every view carries a banner saying the data is synthetic.

## Why Streamlit, not Grafana

Grafana is excellent for a live time-series wall straight off TimescaleDB, but the report card
needs the Python risk model and its reasons. One Streamlit app keeps everything in Python; a
Grafana pit wall can come later.

## Tests

`tests/test_end_to_end.py` builds a tiny synthetic world (150 training drivers, 20 fleet
drivers), runs features, training and pricing on it, then renders all three views with
Streamlit's `AppTest` and checks none raises an error. The pit wall was also checked by hand
against the running database: with a live database it switches to live mode and shows the
measured delay.
