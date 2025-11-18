"""
Tests for R32 refrigerant compressor using IDAES Helmholtz EOS.

This test simulates a compressor in a refrigeration cycle with R32 refrigerant.
"""
import pytest

from pyomo.environ import ConcreteModel, value, Constraint, units as pyunits

from idaes.core import FlowsheetBlock
from idaes.models.unit_models import Compressor
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.solvers import get_solver
from idaes.models.properties.general_helmholtz import (
    HelmholtzParameterBlock,
    PhaseType,
    StateVars,
)
from idaes.models.properties.general_helmholtz import helmholtz_available


# Set up solver
solver = get_solver()

@pytest.mark.integration
def test_r32_compressor_isentropic():
    """
    Test R32 compressor with isentropic efficiency.

    This simulates a typical refrigeration compressor operating with R32 refrigerant.
    Inlet conditions: saturated vapor at low pressure (~5 bar, ~0°C)
    Outlet conditions: superheated vapor at high pressure (~20 bar)
    """
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)

    # Create property package for R32
    m.fs.properties = HelmholtzParameterBlock(
        pure_component="r32",
        phase_presentation=PhaseType.LG,
        state_vars=StateVars.PH,
    )

    # Create compressor unit model
    m.fs.compressor = Compressor(
        property_package=m.fs.properties,
        compressor=True,  # True for compressor, False for turbine
    )

    # Set inlet conditions - saturated vapor at ~5 bar (typical evaporator pressure)
    # For R32, this corresponds to roughly 0°C saturation temperature
    m.fs.compressor.inlet.flow_mol.fix(1.0)  # mol/s
    m.fs.compressor.inlet.pressure.fix(500000)  # 5 bar in Pa
    m.fs.compressor.inlet.enth_mol.fix(12000)

    # Set outlet pressure - typical condenser pressure (~20 bar)
    m.fs.compressor.outlet.pressure.fix(2000000)  # 20 bar in Pa

    # Set isentropic efficiency (typical value for refrigeration compressor)
    m.fs.compressor.efficiency_isentropic.fix(0.80)

    # Initialize and solve
    m.fs.compressor.initialize(outlvl=5)

    assert degrees_of_freedom(m) == 0

    results = solver.solve(m, tee=True)


    # Check that solver converged
    assert results.solver.termination_condition == "optimal"

    # Access properties
    prop_in = m.fs.compressor.control_volume.properties_in[0]
    prop_out = m.fs.compressor.control_volume.properties_out[0]

    # Verify results
    print("\n" + "="*60)
    print("R32 COMPRESSOR SIMULATION RESULTS")
    print("="*60)
    print(f"\nInlet Conditions:")
    print(f"  Temperature: {value(prop_in.temperature):.2f} K ({value(prop_in.temperature)-273.15:.2f} °C)")
    print(f"  Pressure: {value(prop_in.pressure)/1e5:.2f} bar")
    print(f"  Enthalpy: {value(prop_in.enth_mol):.2f} J/mol")
    print(f"  Vapor Fraction: {value(prop_in.phase_frac['Vap']):.4f}")

    print(f"\nOutlet Conditions:")
    print(f"  Temperature: {value(prop_out.temperature):.2f} K ({value(prop_out.temperature)-273.15:.2f} °C)")
    print(f"  Pressure: {value(prop_out.pressure)/1e5:.2f} bar")
    print(f"  Enthalpy: {value(prop_out.enth_mol):.2f} J/mol")
    print(f"  Vapor Fraction: {value(prop_out.phase_frac['Vap']):.4f}")

    print(f"\nCompressor Performance:")
    print(f"  Isentropic Efficiency: {value(m.fs.compressor.efficiency_isentropic[0]):.2%}")
    print(f"  Work Required: {value(m.fs.compressor.work_mechanical[0]):.2f} W")
    print(f"  Specific Work: {value(m.fs.compressor.work_mechanical[0])/value(m.fs.compressor.inlet.flow_mol[0]):.2f} J/mol")
    print("="*60 + "\n")

    m.fs.compressor.inlet.display()
