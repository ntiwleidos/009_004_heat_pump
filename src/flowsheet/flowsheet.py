"""
Heat Pump Flowsheet - Single File Version
Complete heat pump model with compressor and heat exchanger in one file.
"""

from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
import idaes.logger as idaeslog
from pyomo.environ import ConcreteModel, units as pyunits
from idaes.core import FlowsheetBlock
from idaes.models.properties.helmholtz.helmholtz import (
    HelmholtzParameterBlock,
    PhaseType,
    StateVars,
)
from idaes.models.properties import iapws95
from idaes.models.unit_models import HeatExchanger
from idaes.models.unit_models.heat_exchanger import delta_temperature_amtd_callback
from idaes.models.unit_models.pressure_changer import (
    Compressor,
    ThermodynamicAssumption,
)
from pyomo.network import Arc
from pyomo.opt import TerminationCondition
import pyomo.environ as pyo
from idaes.core.util.initialization import propagate_state


def build_heatpump_flowsheet():
    """
    Build a heat pump flowsheet with compressor and condenser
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

    # Create compressor
    m.fs.compressor = Compressor(
        dynamic=False,
        property_package=m.fs.properties_refrig,
        compressor=True,
        thermodynamic_assumption=ThermodynamicAssumption.isentropic,
    )

    # Create heat exchanger (condenser)
    m.fs.condenser = HeatExchanger(
        delta_temperature_callback=delta_temperature_amtd_callback,
        hot_side_name="refrigerant",
        cold_side_name="water",
        refrigerant={"property_package": m.fs.properties_refrig},
        water={"property_package": m.fs.properties_water},
    )

    # Create connection arc
    m.fs.comp_to_condenser = Arc(
        source=m.fs.compressor.outlet,
        destination=m.fs.condenser.refrigerant_inlet
    )

    return m


def set_inputs(m):
    """
    Set input conditions for the heat pump
    """
    # Set refrigerant inlet conditions - saturated vapor at ~5 bar
    m.fs.compressor.inlet.flow_mol.fix(100.0)  # mol/s
    m.fs.compressor.inlet.pressure.fix(500000)  # 5 bar in Pa
    m.fs.compressor.inlet.enth_mol.fix(12000)  # J/mol

    # Set compressor outlet pressure and efficiency
    m.fs.compressor.outlet.pressure.fix(2000000)  # 20 bar
    m.fs.compressor.efficiency_isentropic.fix(0.80)

    # Set water side conditions
    m.fs.condenser.water_inlet.flow_mol.fix(300.0)  # mol/s
    m.fs.condenser.water_inlet.pressure.fix(101325)  # 1 atm
    m.fs.condenser.water_inlet.enth_mol.fix(8000)  # J/mol

    # Set heat exchanger design parameters
    m.fs.condenser.area.fix(100.0)  # m^2
    m.fs.condenser.overall_heat_transfer_coefficient[0].fix(100)  # W/m^2/K


def initialize_flowsheet(m):
    """
    Initialize the heat pump flowsheet
    """
    print("\n" + "=" * 60)
    print("INITIALIZING HEAT PUMP FLOWSHEET")
    print("=" * 60)

    # Initialize compressor first
    print("\nInitializing compressor...")
    m.fs.compressor.initialize(outlvl=idaeslog.INFO_HIGH)
    print("Compressor initialization complete")

    # Propagate state from compressor to condenser
    print("\nPropagating state to condenser...")
    propagate_state(m.fs.comp_to_condenser)

    # Initialize condenser
    print("\nInitializing condenser...")
    m.fs.condenser.initialize(outlvl=idaeslog.INFO_HIGH)
    print("Condenser initialization complete")

    # Expand arcs to create equality constraints
    print("\nExpanding arcs...")
    pyo.TransformationFactory("network.expand_arcs").apply_to(m.fs)

    # Unfix condenser refrigerant inlet (now connected via arc)
    m.fs.condenser.refrigerant_inlet.flow_mol.unfix()
    m.fs.condenser.refrigerant_inlet.pressure.unfix()
    m.fs.condenser.refrigerant_inlet.enth_mol.unfix()

    print(f"\nDegrees of Freedom: {degrees_of_freedom(m)}")


def solve_flowsheet(m):
    """
    Solve the heat pump flowsheet
    """
    print("\n" + "=" * 60)
    print("SOLVING FLOWSHEET")
    print("=" * 60)

    solver = get_solver()
    results = solver.solve(m, tee=True)

    # Check convergence
    if results.solver.termination_condition != TerminationCondition.optimal:
        print("\nWARNING: Solver did not converge to optimal solution")
        print(f"Termination condition: {results.solver.termination_condition}")
    else:
        print("\nSolver converged successfully!")

    return results


def display_results(m):
    """
    Display heat pump results
    """
    print("\n" + "=" * 60)
    print("HEAT PUMP RESULTS")
    print("=" * 60)

    print("\n--- COMPRESSOR ---")
    print(f"Inlet Temperature: {m.fs.compressor.control_volume.properties_in[0].temperature() - 273.15:.2f} °C")
    print(f"Inlet Pressure: {m.fs.compressor.inlet.pressure[0]() / 1e5:.2f} bar")
    print(f"Outlet Temperature: {m.fs.compressor.control_volume.properties_out[0].temperature() - 273.15:.2f} °C")
    print(f"Outlet Pressure: {m.fs.compressor.outlet.pressure[0]() / 1e5:.2f} bar")
    print(f"Work Required: {m.fs.compressor.work_mechanical[0]() / 1000:.2f} kW")
    print(f"Isentropic Efficiency: {m.fs.compressor.efficiency_isentropic[0]() * 100:.1f}%")

    print("\n--- CONDENSER ---")
    print(f"Heat Transfer: {m.fs.condenser.heat_duty[0]() / 1000:.2f} kW")
    
    print("\n--- PERFORMANCE ---")
    cop = abs(m.fs.condenser.heat_duty[0]() / m.fs.compressor.work_mechanical[0]())
    print(f"Coefficient of Performance (COP): {cop:.2f}")

    print("\n" + "=" * 60)


def main():
    """
    Main function to run the heat pump simulation
    """
    # Build the flowsheet
    m = build_heatpump_flowsheet()

    # Set input conditions
    set_inputs(m)

    # Initialize
    initialize_flowsheet(m)

    # Solve
    results = solve_flowsheet(m)

    # Display results
    if results.solver.termination_condition == TerminationCondition.optimal:
        display_results(m)

    return m


if __name__ == "__main__":
    model = main()
