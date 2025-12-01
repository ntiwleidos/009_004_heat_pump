"""
Heat Pump Flowsheet - Single File Version
Complete heat pump model with compressor, condenser, expansion valve, and evaporator.
"""

from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
import idaes.logger as idaeslog
from pyomo.environ import ConcreteModel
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
from pyomo.network import Arc, SequentialDecomposition
from pyomo.opt import TerminationCondition
import pyomo.environ as pyo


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
        source=m.fs.compressor.outlet, destination=m.fs.condenser.refrigerant_inlet
    )

    m.fs.condenser_to_valve = Arc(
        source=m.fs.condenser.refrigerant_outlet, destination=m.fs.valve.inlet
    )

    m.fs.valve_to_evaporator = Arc(
        source=m.fs.valve.outlet, destination=m.fs.evaporator.refrigerant_inlet
    )

    # Close the loop - this creates the recycle
    m.fs.evaporator_to_compressor = Arc(
        source=m.fs.evaporator.refrigerant_outlet, destination=m.fs.compressor.inlet
    )

    return m


def set_inputs(m):
    """
    Set input conditions for the heat pump
    """
    # Set refrigerant inlet conditions - saturated vapor at ~5 bar
    m.fs.compressor.inlet.flow_mol[0].value = 100.0  # mol/s - initial guess only
    m.fs.compressor.inlet.pressure[0].value = 500000  # 5 bar in Pa - initial guess only
    m.fs.compressor.inlet.enth_mol[0].value = 12000  # J/mol - initial guess only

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
    Initialize the heat pump flowsheet with sequential decomposition
    """
    print("\n" + "=" * 60)
    print("INITIALIZING HEAT PUMP FLOWSHEET WITH SEQUENTIAL DECOMPOSITION")
    print("=" * 60)
    print("\nExpanding arcs...")
    pyo.TransformationFactory("network.expand_arcs").apply_to(m.fs)

    # Set up sequential decomposition
    seq = SequentialDecomposition()
    seq.options.select_tear_method = "heuristic"
    seq.options.tear_method = "Wegstein"
    seq.options.iterLim = 10

    print("\nCreating flowsheet graph and setting tear stream...")
    G = seq.create_graph(m.fs)

    # Manually specify the tear stream - evaporator to compressor (the recycle)
    tear_set = [m.fs.evaporator_to_compressor]
    seq.set_tear_set(tear_set)
    order = seq.calculation_order(G)

    print(f"Tear set: {[arc.name for arc in tear_set]}")
    print("\nCalculation order:")
    for o in order:
        print(o[0].name)

    # Provide initial guesses for the tear stream
    tear_guesses = {
        "flow_mol": 100.0,
        "enth_mol": 25000.0,
        "pressure": 500000.0,
    }

    # Set initial guesses on the tear stream
    print("\nSetting initial guesses for tear stream...")
    for arc in tear_set:
        tear_stream = arc.source
        tear_stream.flow_mol[0].value = tear_guesses["flow_mol"]
        tear_stream.enth_mol[0].value = tear_guesses["enth_mol"]
        tear_stream.pressure[0].value = tear_guesses["pressure"]
        print(
            f"  {arc.name}: flow={tear_guesses['flow_mol']}, P={tear_guesses['pressure'] / 1e5:.1f} bar, H={tear_guesses['enth_mol']} J/mol"
        )

    # Run sequential decomposition initialization
    print("\nRunning sequential decomposition...")
    try:
        seq.run(m.fs, lambda u: u.initialize(outlvl=idaeslog.DEBUG))
        print("\nSequential decomposition complete!")
    except Exception as e:
        print(f"\n{'!' * 60}")
        print("COMPRESSOR FAILED - INLET/OUTLET STATE:")
        print(f"{'!' * 60}")
        inlet = m.fs.compressor.control_volume.properties_in[0]
        outlet = m.fs.compressor.control_volume.properties_out[0]
        print(f"\nINLET:")
        print(f"  Flow: {inlet.flow_mol.value:.2f} mol/s")
        print(f"  P: {inlet.pressure.value / 1e5:.2f} bar")
        print(f"  H: {inlet.enth_mol.value:.1f} J/mol")
        print(f"  T: {pyo.value(inlet.temperature):.2f} K")
        print(f"\nOUTLET (target):")
        print(f"  Flow: {outlet.flow_mol.value:.2f} mol/s")
        print(f"  P: {outlet.pressure.value / 1e5:.2f} bar")
        print(f"  H: {outlet.enth_mol.value:.1f} J/mol")
        print(f"  T: {pyo.value(outlet.temperature):.2f} K")
        raise

    print(f"\nDegrees of Freedom: {degrees_of_freedom(m)}")
    return seq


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
    print(
        f"Isentropic Efficiency: {m.fs.compressor.efficiency_isentropic[0]() * 100:.1f}%"
    )

    print("\n--- CONDENSER ---")
    print(f"Heat Transfer: {m.fs.condenser.heat_duty[0]() / 1000:.2f} kW")

    print("\n--- EXPANSION VALVE ---")
    print(f"Inlet Pressure: {m.fs.valve.inlet.pressure[0]() / 1e5:.2f} bar")
    print(f"Outlet Pressure: {m.fs.valve.outlet.pressure[0]() / 1e5:.2f} bar")

    print("\n--- EVAPORATOR ---")
    print(f"Heat Transfer: {m.fs.evaporator.heat_duty[0]() / 1000:.2f} kW")

    print("\n--- PERFORMANCE ---")
    cop_heating = abs(
        m.fs.condenser.heat_duty[0]() / m.fs.compressor.work_mechanical[0]()
    )
    cop_cooling = abs(
        m.fs.evaporator.heat_duty[0]() / m.fs.compressor.work_mechanical[0]()
    )
    print(f"COP (Heating): {cop_heating:.2f}")
    print(f"COP (Cooling): {cop_cooling:.2f}")

    print("\n--- ENERGY BALANCE CHECK ---")
    q_cond = m.fs.condenser.heat_duty[0]()
    q_evap = m.fs.evaporator.heat_duty[0]()
    w_comp = m.fs.compressor.work_mechanical[0]()
    print(f"Condenser Heat: {q_cond / 1000:.2f} kW")
    print(f"Evaporator Heat: {q_evap / 1000:.2f} kW")
    print(f"Compressor Work: {w_comp / 1000:.2f} kW")
    print(
        f"Energy Balance (Q_cond - Q_evap - W_comp): {(q_cond - q_evap - w_comp) / 1000:.2f} kW"
    )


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
