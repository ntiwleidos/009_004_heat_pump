"""
Heat Pump Flowsheet - Single File Version
Complete heat pump model with compressor, condenser, expansion valve, and evaporator.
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
    PressureChanger,
)
from pyomo.network import Arc
from pyomo.opt import TerminationCondition
import pyomo.environ as pyo
from idaes.core.util.initialization import propagate_state


def build_heatpump_flowsheet():
    """
    Build a heat pump flowsheet with compressor, condenser, expansion valve, and evaporator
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

    # Create heat exchanger (condenser) - hot side
    m.fs.condenser = HeatExchanger(
        delta_temperature_callback=delta_temperature_amtd_callback,
        hot_side_name="refrigerant",
        cold_side_name="water",
        refrigerant={"property_package": m.fs.properties_refrig},
        water={"property_package": m.fs.properties_water},
    )

    # Create expansion valve
    m.fs.valve = PressureChanger(
        dynamic=False,
        property_package=m.fs.properties_refrig,
        compressor=False,
        thermodynamic_assumption=ThermodynamicAssumption.adiabatic,
    )

    # Create evaporator - cold side
    m.fs.evaporator = HeatExchanger(
        delta_temperature_callback=delta_temperature_amtd_callback,
        hot_side_name="water",
        cold_side_name="refrigerant",
        refrigerant={"property_package": m.fs.properties_refrig},
        water={"property_package": m.fs.properties_water},
    )

    # Create connection arcs
    m.fs.comp_to_condenser = Arc(
        source=m.fs.compressor.outlet,
        destination=m.fs.condenser.refrigerant_inlet
    )

    m.fs.condenser_to_valve = Arc(
        source=m.fs.condenser.refrigerant_outlet,
        destination=m.fs.valve.inlet
    )

    m.fs.valve_to_evaporator = Arc(
        source=m.fs.valve.outlet,
        destination=m.fs.evaporator.refrigerant_inlet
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

    # Set condenser water side conditions
    m.fs.condenser.water_inlet.flow_mol.fix(300.0)  # mol/s
    m.fs.condenser.water_inlet.pressure.fix(101325)  # 1 atm
    m.fs.condenser.water_inlet.enth_mol.fix(8000)  # J/mol

    # Set condenser design parameters
    m.fs.condenser.area.fix(100.0)  # m^2
    m.fs.condenser.overall_heat_transfer_coefficient[0].fix(100)  # W/m^2/K

    # Set valve outlet pressure (to evaporator pressure)
    m.fs.valve.outlet.pressure.fix(500000)  # 5 bar - same as compressor inlet

    # Set evaporator water side conditions (cold water source)
    m.fs.evaporator.water_inlet.flow_mol.fix(300.0)  # mol/s
    m.fs.evaporator.water_inlet.pressure.fix(101325)  # 1 atm
    m.fs.evaporator.water_inlet.enth_mol.fix(4000)  # J/mol - colder water

    # Set evaporator design parameters (same size as condenser)
    m.fs.evaporator.area.fix(100.0)  # m^2
    m.fs.evaporator.overall_heat_transfer_coefficient[0].fix(100)  # W/m^2/K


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

    # Propagate state from condenser to valve
    print("\nPropagating state to valve...")
    propagate_state(m.fs.condenser_to_valve)

    # Initialize valve
    print("\nInitializing valve...")
    m.fs.valve.initialize(outlvl=idaeslog.INFO_HIGH)
    print("Valve initialization complete")

    # Propagate state from valve to evaporator
    print("\nPropagating state to evaporator...")
    propagate_state(m.fs.valve_to_evaporator)

    # Initialize evaporator
    print("\nInitializing evaporator...")
    m.fs.evaporator.initialize(outlvl=idaeslog.INFO_HIGH)
    print("Evaporator initialization complete")

    # Expand arcs to create equality constraints
    print("\nExpanding arcs...")
    pyo.TransformationFactory("network.expand_arcs").apply_to(m.fs)

    # Unfix intermediate stream variables (now connected via arcs)
    m.fs.condenser.refrigerant_inlet.flow_mol.unfix()
    m.fs.condenser.refrigerant_inlet.pressure.unfix()
    m.fs.condenser.refrigerant_inlet.enth_mol.unfix()

    m.fs.valve.inlet.flow_mol.unfix()
    m.fs.valve.inlet.pressure.unfix()
    m.fs.valve.inlet.enth_mol.unfix()

    m.fs.evaporator.refrigerant_inlet.flow_mol.unfix()
    m.fs.evaporator.refrigerant_inlet.pressure.unfix()
    m.fs.evaporator.refrigerant_inlet.enth_mol.unfix()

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
    print(f"Inlet Pressure: {m.fs.compressor.inlet.pressure[0]() / 1e5:.2f} bar")
    print(f"Outlet Pressure: {m.fs.compressor.outlet.pressure[0]() / 1e5:.2f} bar")
    print(f"Work Required: {m.fs.compressor.work_mechanical[0]() / 1000:.2f} kW")
    print(f"Isentropic Efficiency: {m.fs.compressor.efficiency_isentropic[0]() * 100:.1f}%")

    print("\n--- CONDENSER ---")
    print(f"Heat Transfer: {m.fs.condenser.heat_duty[0]() / 1000:.2f} kW")

    print("\n--- EXPANSION VALVE ---")
    print(f"Inlet Pressure: {m.fs.valve.inlet.pressure[0]() / 1e5:.2f} bar")
    print(f"Outlet Pressure: {m.fs.valve.outlet.pressure[0]() / 1e5:.2f} bar")

    print("\n--- EVAPORATOR ---")
    print(f"Heat Transfer: {m.fs.evaporator.heat_duty[0]() / 1000:.2f} kW")

    print("\n--- PERFORMANCE ---")
    cop_heating = abs(m.fs.condenser.heat_duty[0]() / m.fs.compressor.work_mechanical[0]())
    cop_cooling = abs(m.fs.evaporator.heat_duty[0]() / m.fs.compressor.work_mechanical[0]())
    print(f"COP (Heating): {cop_heating:.2f}")
    print(f"COP (Cooling): {cop_cooling:.2f}")

    print("\n--- ENERGY BALANCE CHECK ---")
    q_cond = m.fs.condenser.heat_duty[0]()
    q_evap = m.fs.evaporator.heat_duty[0]()
    w_comp = m.fs.compressor.work_mechanical[0]()
    print(f"Condenser Heat: {q_cond / 1000:.2f} kW")
    print(f"Evaporator Heat: {q_evap / 1000:.2f} kW")
    print(f"Compressor Work: {w_comp / 1000:.2f} kW")
    print(f"Energy Balance (Q_cond - Q_evap - W_comp): {(q_cond - q_evap - w_comp) / 1000:.2f} kW")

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
