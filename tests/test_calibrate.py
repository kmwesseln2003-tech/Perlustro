import numpy as np
import pandas as pd
import pytest

from perlustro import calibrate


def test_recovers_cda_from_elevation():
    ride = calibrate.synthetic_ride(cda=0.27, crr=0.0045)
    f = calibrate.fit(ride, 84.0, crr=0.0045)
    assert abs(f.cda - 0.27) < 0.005
    assert f.rmse_m < 0.5


def test_recovers_cda_and_crr_together():
    ride = calibrate.synthetic_ride(cda=0.30, crr=0.0050, seed=3)
    f = calibrate.fit(ride, 84.0, crr=None)
    assert abs(f.cda - 0.30) < 0.01
    assert abs(f.crr - 0.0050) < 0.0007


def test_loop_method_without_elevation():
    ride = calibrate.synthetic_ride(cda=0.25, crr=0.004, laps=3)
    end = ride.t[np.searchsorted(ride.distance, 2 * 3000)]
    flat = calibrate.Ride(ride.t, ride.power, ride.speed, None, None)
    f = calibrate.fit(flat, 84.0, crr=0.004, t_to=end)
    assert f.method == "loop"
    assert abs(f.cda - 0.25) < 0.01


def test_reads_csv(tmp_path):
    ride = calibrate.synthetic_ride(laps=2, noise=False)
    p = tmp_path / "ride.csv"
    pd.DataFrame({"time": ride.t, "power": ride.power, "speed": ride.speed, "altitude": ride.altitude}).to_csv(p, index=False)
    r = calibrate.read_ride(p)
    assert r.altitude is not None and len(r.t) == len(ride.t)
    assert abs(calibrate.fit(r, 84.0, crr=0.0045).cda - 0.27) < 0.005


@pytest.mark.parametrize("power", [np.nan, 0.0])
def test_rejects_ride_without_power(tmp_path, power):
    ride = calibrate.synthetic_ride(laps=1)
    p = tmp_path / "ride.csv"
    pd.DataFrame({"time": ride.t, "power": power, "speed": ride.speed, "altitude": ride.altitude}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="no usable power"):
        calibrate.read_ride(p)
