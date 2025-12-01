"""
Heat Pump Unit Model
A custom unit model that contains a compressor for heat pump applications.
"""

import idaes.logger as idaeslog
from idaes.core import (
    UnitModelBlockData,
    declare_process_block_class,
    useDefault,
)
from idaes.core.solvers import get_solver
from idaes.core.util.config import is_physical_parameter_block
from idaes.core.util.exceptions import InitializationError
from idaes.core.util.misc import add_object_reference
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.unit_models import HeatExchanger
from idaes.models.unit_models.heat_exchanger import (
    HX0DInitializer,
    delta_temperature_amtd_callback,
)
from idaes.models.unit_models.pressure_changer import (
    Compressor,
    ThermodynamicAssumption,
)
from pyomo.common.config import ConfigBlock, ConfigValue
from pyomo.environ import (
    check_optimal_termination,
    TransformationFactory,
)
from pyomo.network import Arc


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
        "property_package_refrig_cycle",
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
        "property_package_refrig_cycle_args",
        ConfigBlock(
            implicit=True,
            description="Arguments to use for constructing property packages",
            doc="""A ConfigBlock with arguments to be passed to a property block(s)
and used when constructing these,
**default** - None.
**Valid values:** {
see property package for documentation.}""",
        ),
    )

    # Heat exchanger property packages
    CONFIG.declare(
        "property_package_water",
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
        "property_package_water_args",
        ConfigBlock(
            implicit=True,
            description="Arguments to use for constructing property packages",
            doc="""A ConfigBlock with arguments to be passed to a property block(s)
and used when constructing these,
**default** - None.
**Valid values:** {
see property package for documentation.}""",
        ),
    )

    def build(self):
        """
        Build the heat pump model by adding an internal compressor.
        """
        super().build()

        self._add_compressor()
        self.hot_side_ex = self._add_heat_exchangers()
        #        self._add_connections()
        self._add_references()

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

        init_log.info("Initializing heat exchangers")
        self.hot_side_ex.initialize()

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

    def _add_compressor(self):
        """Add the compressor unit model"""

        self.compressor = Compressor(
            dynamic=False,
            property_package=self.config.property_package_refrig_cycle,
            property_package_args=self.config.property_package_refrig_cycle_args,
            compressor=True,
            thermodynamic_assumption=ThermodynamicAssumption.isentropic,
        )

    def _add_heat_exchangers(self):
        exchanger = HeatExchanger(
            delta_temperature_callback=delta_temperature_amtd_callback,
            hot_side_name="refrigerant",
            cold_side_name="water",
            refrigerant={"property_package": self.config.property_package_refrig_cycle},
            water={"property_package": self.config.property_package_water},
        )

        return exchanger

    def _add_references(self):
        add_object_reference(self, "compressor_inlet", self.compressor.inlet)
        add_object_reference(self, "compressor_outlet", self.compressor.outlet)

        # Heat exchanger ports
        add_object_reference(self, "water_inlet", self.hot_side_ex.water_inlet)
        add_object_reference(self, "water_outlet", self.hot_side_ex.water_outlet)

    def _add_connections(self):
        """Connect the compressor outlet to the heat exchanger refrigerant inlet"""

        self.comp_to_hx = Arc(
            source=self.compressor.outlet,
            destination=self.hot_side_ex.refrigerant_inlet,
        )
