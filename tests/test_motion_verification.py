"""Check route times and distances against independent calculations."""
import math
import pytest
from simopt_airport_operations.data_classes import TaxiMotionSettings
from simopt_airport_operations.utils import calculate_taxi_motion


@pytest.mark.parametrize("length,limit", [(10,36),(1000,36),(1,5),(45,19)])
def test_single_edge_triangular_or_trapezoidal(length,limit):
    settings = TaxiMotionSettings()
    s, = calculate_taxi_motion(("a","b"),[length],[limit],[],settings)
    a,b = .4,.5
    peak = min(limit/3.6, math.sqrt(2*length*a*b/(a+b)))
    expected_cruise = max(0,length-peak**2/(2*a)-peak**2/(2*b))/peak
    assert s.entry_speed_mps == s.exit_speed_mps == 0
    assert s.peak_speed_mps == pytest.approx(peak)
    assert s.duration_min == pytest.approx((peak/a + expected_cruise + peak/b)/60)
    distance = ((s.entry_speed_mps+s.peak_speed_mps)*s.acceleration_s/2
                +s.peak_speed_mps*s.cruise_s
                +(s.peak_speed_mps+s.exit_speed_mps)*s.braking_s/2)
    assert distance == pytest.approx(length)
