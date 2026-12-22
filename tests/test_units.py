import numpy as np
import pytest

from gusset.core.units import IN_LBF_S, MM_KG_MS, MM_T_S, SI, UnitError


def test_stress_and_density_in_mm_t_s():
    assert MM_T_S.to_model("210 GPa", "stress") == pytest.approx(210000.0)
    assert MM_T_S.to_model("7850 kg/m^3", "density") == pytest.approx(7.85e-9)
    assert MM_T_S.unit("force") == "N" and MM_T_S.unit("stress") == "MPa"
    assert MM_KG_MS.unit("stress") == "GPa" and SI.unit("density") == "kg/m**3"
    assert MM_T_S.to_model("1 N") == pytest.approx(1.0)


def test_plain_numbers_pass_through():
    assert SI.to_model(3.5) == 3.5
    np.testing.assert_allclose(SI.to_model([1, 2]), [1, 2])


def test_dimension_check():
    with pytest.raises(UnitError):
        MM_T_S.to_model("5 mm", "stress")


def test_g_and_imperial():
    assert MM_T_S.to_model("1 g_0", "acceleration") == pytest.approx(9806.65)
    assert IN_LBF_S.to_model("1 psi", "stress") == pytest.approx(1.0)
    assert IN_LBF_S.to_model("1 lbf", "force") == pytest.approx(1.0)
    assert MM_KG_MS.to_model("1 kN", "force") == pytest.approx(1.0)


def test_temperature_offset():
    assert SI.to_model("20 degC", "temperature") == pytest.approx(293.15)
    assert SI.to_model("1 W/(m*K)", "thermal_conductivity") == pytest.approx(1.0)


def test_scale_between_systems():
    assert SI.scale_to(MM_T_S, "stress") == pytest.approx(1e-6)
    assert MM_T_S.from_model(210000.0, "stress", "GPa") == pytest.approx(210.0)
