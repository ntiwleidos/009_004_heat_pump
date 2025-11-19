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
"""
Heat Pump Unit Model Test
"""
from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
import idaes.logger as idaeslog
from units.heat_pump import HeatPump
from pyomo.environ import ConcreteModel, units as pyunits
from idaes.core import FlowsheetBlock
from idaes.models.properties.helmholtz.helmholtz import (
    HelmholtzParameterBlock,
    PhaseType,
    StateVars,
)
from idaes.models.properties import iapws95
from pyomo.opt import TerminationCondition


def test_heatpump_model():
    """
    Test the HeatPump unit model with compressor and heat exchanger
    """
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)

    # Create property package for R32 (refrigerant)
    m.fs.properties_refrig = HelmholtzParameterBlock(
        pure_component="r32",
        phase_presentation=PhaseType.LG,
        state_vars=StateVars.PH,
    )

    # Create property package for water (IAPWS95)
    m.fs.properties_water = iapws95.Iapws95ParameterBlock()

    # Create heat pump unit model
    m.fs.heatpump = HeatPump(
        property_package_refrig_cycle=m.fs.properties_refrig,
        property_package_water=m.fs.properties_water,
    )

    # Set refrigerant inlet conditions - saturated vapor at ~5 bar
    m.fs.heatpump.compressor_inlet.flow_mol.fix(100.0)  # mol/s
    m.fs.heatpump.compressor_inlet.pressure.fix(500000)  # 5 bar in Pa
    m.fs.heatpump.compressor_inlet.enth_mol.fix(12000)  # J/mol

    # Set compressor outlet pressure - typical condenser pressure (~20 bar)
    m.fs.heatpump.compressor_outlet.pressure.fix(2000000)  # 20 bar in Pa

    # Set isentropic efficiency
    m.fs.heatpump.compressor.efficiency_isentropic.fix(0.80)

    m.fs.heatpump.hot_side_ex.refrigerant_inlet.flow_mol.fix(100.0)  # mol/s
    m.fs.heatpump.hot_side_ex.refrigerant_inlet.pressure.fix(101325)  # 1 atm in Pa
    m.fs.heatpump.hot_side_ex.refrigerant_inlet.enth_mol.fix(12000)  # ~25°C liquid water

    # Set water side inlet conditions - 25°C at 1 atm
    m.fs.heatpump.hot_side_ex.water_inlet.flow_mol.fix(100.0)  # mol/s
    m.fs.heatpump.hot_side_ex.water_inlet.pressure.fix(101325)  # 1 atm in Pa
    m.fs.heatpump.hot_side_ex.water_inlet.enth_mol.fix(12000)  # ~25°C liquid water

    # Set heat exchanger area or approach temperature
    m.fs.heatpump.hot_side_ex.area.fix(100.0)  # m^2
    m.fs.heatpump.hot_side_ex.overall_heat_transfer_coefficient[0].fix(100)

    # Initialize and solve
    print(f"Degrees of freedom before initialization: {degrees_of_freedom(m)}")

    m.fs.heatpump.initialize(outlvl=idaeslog.INFO_HIGH)

    assert degrees_of_freedom(m) == 0, "Model should be square (0 DOF)"

    from pyomo.network import Arc
    import pyomo.environ as pyo

    m.fs.heatpump.hot_side_ex.refrigerant_inlet.flow_mol.unfix()
    m.fs.heatpump.hot_side_ex.refrigerant_inlet.pressure.unfix()
    m.fs.heatpump.hot_side_ex.refrigerant_inlet.enth_mol.unfix()

    # Create the arc to connect compressor outlet to heat exchanger refrigerant inlet
    m.fs.heatpump.comp_to_hx = Arc(
        source=m.fs.heatpump.compressor.outlet,
        destination=m.fs.heatpump.hot_side_ex.refrigerant_inlet
    )

    # Expand the arcs (this creates the equality constraints)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m.fs.heatpump)

    m.fs.heatpump.hot_side_ex.water_inlet.flow_mol.fix(300.0)  # mol/s

    solver = get_solver()
    results = solver.solve(m, tee=True)
    
    # Check convergence
    assert results.solver.termination_condition == TerminationCondition.optimal

    # Display results
    print("\n" + "=" * 60)
    print("HEAT PUMP RESULTS")
    print("=" * 60)
    print("\n--- COMPRESSOR ---")
    print(
        f"Inlet Temperature: {m.fs.heatpump.compressor.control_volume.properties_in[0].temperature() - 273.15:.2f} °C"
    )
    print(
        f"Inlet Pressure: {m.fs.heatpump.compressor_inlet.pressure[0]() / 1e5:.2f} bar"
    )
    print(
        f"Outlet Temperature: {m.fs.heatpump.compressor.control_volume.properties_out[0].temperature() - 273.15:.2f} °C"
    )
    print(
        f"Outlet Pressure: {m.fs.heatpump.compressor_outlet.pressure[0]() / 1e5:.2f} bar"
    )
    print(
        f"Work Required: {m.fs.heatpump.compressor.work_mechanical[0]() / 1000:.2f} kW"
    )
    print(
        f"Isentropic Efficiency: {m.fs.heatpump.compressor.efficiency_isentropic[0]() * 100:.1f}%"
    )

    print("\n--- HEAT EXCHANGER (CONDENSER) ---")

    print(
        f"Heat Transfer: {m.fs.heatpump.hot_side_ex.heat_duty[0]() / 1000:.2f} kW"
    )

    print("\n--- PERFORMANCE ---")
    cop = abs(m.fs.heatpump.hot_side_ex.heat_duty[0]() / m.fs.heatpump.compressor.work_mechanical[0]())

    print("=" * 60)
    return m

