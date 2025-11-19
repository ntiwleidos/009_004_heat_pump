"""
Heat Pump Unit Model
A custom unit model that contains a compressor for heat pump applications.
"""

from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
import idaes.logger as idaeslog
from units.heat_pump import HeatPump
from pyomo.environ import ConcreteModel
from idaes.core import FlowsheetBlock
from idaes.models.properties.helmholtz.helmholtz import (
    HelmholtzParameterBlock,
    PhaseType,
    StateVars,
)
from pyomo.opt import TerminationCondition


# Example usage test
def test_heatpump_model():
    """
    Test the HeatPump unit model
    """

    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)

    # Create property package for R32
    m.fs.properties = HelmholtzParameterBlock(
        pure_component="r32",
        phase_presentation=PhaseType.LG,
        state_vars=StateVars.PH,
    )

    # Create heat pump unit model
    m.fs.heatpump = HeatPump(
        property_package_refrig_cycle=m.fs.properties,
    )

    # Set inlet conditions - saturated vapor at ~5 bar
    m.fs.heatpump.compressor_inlet.flow_mol.fix(100.0)  # mol/s
    m.fs.heatpump.compressor_inlet.pressure.fix(500000)  # 5 bar in Pa
    m.fs.heatpump.compressor_inlet.enth_mol.fix(12000)  # J/mol

    # Set outlet pressure - typical condenser pressure (~20 bar)
    m.fs.heatpump.compressor_outlet.pressure.fix(2000000)  # 20 bar in Pa

    # Set isentropic efficiency
    m.fs.heatpump.compressor.efficiency_isentropic.fix(0.80)

    # Initialize and solve
    print(f"Degrees of freedom before initialization: {degrees_of_freedom(m)}")
    m.fs.heatpump.initialize(outlvl=idaeslog.INFO_HIGH)

    assert degrees_of_freedom(m) == 0, "Model should be square (0 DOF)"

    solver = get_solver()
    results = solver.solve(m, tee=True)

    # Check convergence
    assert results.solver.termination_condition == TerminationCondition.optimal

    # Display results
    print("\n" + "=" * 60)
    print("HEAT PUMP RESULTS")
    print("=" * 60)
    print(
        f"Inlet Temperature: {m.fs.heatpump.compressor.control_volume.properties_in[0].temperature() - 273.15:.2f} °C"
    )
    print(
        f"Compressor_Inlet Pressure: {m.fs.heatpump.compressor_inlet.pressure[0]() / 1e5:.2f} bar"
    )
    print(
        f"Compressor_Inlet Enthalpy: {m.fs.heatpump.compressor_inlet.enth_mol[0]():.2f} J/mol"
    )
    print(
        f"\nOutlet Temperature: {m.fs.heatpump.compressor.control_volume.properties_out[0].temperature() - 273.15:.2f} °C"
    )
    print(
        f"Compressor_Outlet Pressure: {m.fs.heatpump.compressor_outlet.pressure[0]() / 1e5:.2f} bar"
    )
    print(
        f"Compressor_Outlet Enthalpy: {m.fs.heatpump.compressor_outlet.enth_mol[0]():.2f} J/mol"
    )
    print(
        f"\nWork Required: {m.fs.heatpump.compressor.work_mechanical[0]() / 1000:.2f} kW"
    )
    print(
        f"Isentropic Efficiency: {m.fs.heatpump.compressor.efficiency_isentropic[0]() * 100:.1f}%"
    )
    print("=" * 60)

    return m
