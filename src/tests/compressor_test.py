"""
Heat Pump Unit Model
A custom unit model that contains a compressor for heat pump applications.
"""
from pyomo.environ import (
    Var,
    check_optimal_termination,
    units as pyunits,
)
from idaes.core import (
    declare_process_block_class,
    UnitModelBlockData,
    useDefault,
)
from idaes.core.util.config import is_physical_parameter_block
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from pyomo.common.config import ConfigBlock, ConfigValue
from idaes.models.unit_models.pressure_changer import (
    Compressor,
    ThermodynamicAssumption,
)
from idaes.core.solvers import get_solver
from idaes.core.util.model_statistics import degrees_of_freedom
import idaes.logger as idaeslog
from idaes.core.util.misc import add_object_reference


@declare_process_block_class("HeatPump")
class HeatPumpData(UnitModelBlockData):
    """
    Heat Pump unit model that contains a compressor.

    This model represents a heat pump with:
    - Inlet port (flow_mol, enth_mol, pressure)
    - Outlet port (flow_mol, enth_mol, pressure)
    - Internal compressor with isentropic efficiency
    """

    CONFIG = UnitModelBlockData.CONFIG()
    CONFIG.declare(
        "property_package",
        ConfigValue(
            default=useDefault,
            domain=is_physical_parameter_block,
            description="Property package to use for control volume",
            doc="""Property parameter object used to define property calculations,
**default** - useDefault.
**Valid values:** {
**useDefault** - use default package from parent model or flowsheet,
**PhysicalParameterObject** - a PhysicalParameterBlock object.}""",
        ),
    )
    CONFIG.declare(
        "property_package_args",
        ConfigBlock(
            implicit=True,
            description="Arguments to use for constructing property packages",
            doc="""A ConfigBlock with arguments to be passed to a property block(s)
and used when constructing these,
**default** - None.
**Valid values:** {
see property package for documentation.}""",
            )
        )

    def build(self):
        """
        Build the heat pump model by adding an internal compressor.
        """
        super().build()

        # Add the compressor unit model
        self.compressor = Compressor(
            dynamic=False,
            property_package=self.config.property_package,
            property_package_args=self.config.property_package_args,
            compressor=True,
            thermodynamic_assumption=ThermodynamicAssumption.isentropic,
        )

        add_object_reference(self, "inlet", self.compressor.inlet)
        add_object_reference(self, "outlet", self.compressor.outlet)


    def initialize(
        self,
        state_args=None,
        outlvl=idaeslog.NOTSET,
        solver=None,
        optarg=None,
    ):
        """
        Initialize the heat pump model.

        Args:
            state_args: Initial state arguments for property packages
            outlvl: Logging level
            solver: Solver to use for initialization
            optarg: Solver options
        """
        init_log = idaeslog.getInitLogger(self.name, outlvl, tag="unit")
        solve_log = idaeslog.getSolveLogger(self.name, outlvl, tag="unit")

        # Initialize the compressor
        init_log.info("Initializing compressor")
        self.compressor.initialize(
            state_args=state_args,
            outlvl=outlvl,
            solver=solver,
            optarg=optarg,
        )

        init_log.info("Initialization Step 1 (Compressor) Complete")

        # Check degrees of freedom
        if degrees_of_freedom(self) != 0:
            raise InitializationError(
                f"{self.name} degrees of freedom were not 0 at the end "
                f"of initialization. DoF = {degrees_of_freedom(self)}"
            )

        # Solve the complete model
        opt = get_solver(solver, optarg)

        with idaeslog.solver_log(solve_log, idaeslog.DEBUG) as slc:
            res = opt.solve(self, tee=slc.tee)

        init_log.info(f"Initialization Complete: {idaeslog.condition(res)}")

        if not check_optimal_termination(res):
            raise InitializationError(f"Unit model {self.name} failed to initialize")

        return res


# Example usage test
def test_heatpump_model():
    """
    Test the HeatPump unit model with R32 refrigerant.
    """
    from pyomo.environ import ConcreteModel
    from idaes.core import FlowsheetBlock
    from idaes.models.properties.helmholtz.helmholtz import (
        HelmholtzParameterBlock,
        PhaseType,
        StateVars,
    )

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
        property_package=m.fs.properties,
    )

    # Set inlet conditions - saturated vapor at ~5 bar
    m.fs.heatpump.inlet.flow_mol.fix(1.0)  # mol/s
    m.fs.heatpump.inlet.pressure.fix(500000)  # 5 bar in Pa
    m.fs.heatpump.inlet.enth_mol.fix(12000)  # J/mol

    # Set outlet pressure - typical condenser pressure (~20 bar)
    m.fs.heatpump.outlet.pressure.fix(2000000)  # 20 bar in Pa

    # Set isentropic efficiency
    m.fs.heatpump.compressor.efficiency_isentropic.fix(0.80)

    # Initialize and solve
    print(f"Degrees of freedom before initialization: {degrees_of_freedom(m)}")
    m.fs.heatpump.initialize(outlvl=idaeslog.INFO_HIGH)

    assert degrees_of_freedom(m) == 0, "Model should be square (0 DOF)"

    solver = get_solver()
    results = solver.solve(m, tee=True)

    # Check convergence
    from pyomo.opt import TerminationCondition
    assert results.solver.termination_condition == TerminationCondition.optimal

    # Display results
    print("\n" + "="*60)
    print("HEAT PUMP RESULTS")
    print("="*60)
    print(f"Inlet Temperature: {m.fs.heatpump.compressor.control_volume.properties_in[0].temperature() - 273.15:.2f} °C")
    print(f"Inlet Pressure: {m.fs.heatpump.inlet.pressure[0]() / 1e5:.2f} bar")
    print(f"Inlet Enthalpy: {m.fs.heatpump.inlet.enth_mol[0]():.2f} J/mol")
    print(f"\nOutlet Temperature: {m.fs.heatpump.compressor.control_volume.properties_out[0].temperature() - 273.15:.2f} °C")
    print(f"Outlet Pressure: {m.fs.heatpump.outlet.pressure[0]() / 1e5:.2f} bar")
    print(f"Outlet Enthalpy: {m.fs.heatpump.outlet.enth_mol[0]():.2f} J/mol")
    print(f"\nWork Required: {m.fs.heatpump.compressor.work_mechanical[0]() / 1000:.2f} kW")
    print(f"Isentropic Efficiency: {m.fs.heatpump.compressor.efficiency_isentropic[0]() * 100:.1f}%")
    print("="*60)

    return m
