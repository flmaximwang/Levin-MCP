"""Built-in registry of Levin Harness MCP plugins and default ports."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PluginSpec:
    """Metadata for a Levin Harness MCP plugin server."""

    name: str
    port: int
    entry: str
    description: str
    gpu: bool = True
    notes: str = ""
    default_path: str = "/mcp"


PLUGINS: tuple[PluginSpec, ...] = (
    PluginSpec(
        name="proteinmpnn",
        port=8201,
        entry="mcp/runner/server.py",
        description="Inverse-folding protein sequence design (ProteinMPNN)",
        gpu=True,
        notes="Exposes model_readiness in addition to health/preflight.",
    ),
    PluginSpec(
        name="ligandmpnn",
        port=8202,
        entry="mcp/runner/server.py",
        description="Ligand-aware protein sequence design (LigandMPNN)",
        gpu=True,
    ),
    PluginSpec(
        name="protenix-v2",
        port=8203,
        entry="mcp/runner/server.py",
        description="Biomolecular structure prediction (Protenix v2)",
        gpu=True,
    ),
    PluginSpec(
        name="pyrosetta",
        port=8204,
        entry="mcp/pyrosetta/server.py",
        description="Rosetta scoring, packing, and relaxation (PyRosetta)",
        gpu=False,
        notes="Custom entry path: mcp/pyrosetta/server.py.",
    ),
    PluginSpec(
        name="gromacs",
        port=8205,
        entry="mcp/runner/server.py",
        description="Molecular dynamics simulation (GROMACS)",
        gpu=True,
    ),
    PluginSpec(
        name="opendde-preview",
        port=8206,
        entry="mcp/runner/server.py",
        description="Complex folding and template preparation (OpenDDE)",
        gpu=True,
        notes="Requires LEVIN_PLUGIN_RUNTIME_DATA_DIR via --pass-environment.",
    ),
    PluginSpec(
        name="proteinhunter",
        port=8207,
        entry="mcp/runner/server.py",
        description="Boltz2 diffusion binder design (ProteinHunter)",
        gpu=True,
    ),
    PluginSpec(
        name="thermompnn",
        port=8208,
        entry="mcp/runner/server.py",
        description="Thermostability ddG prediction and mutation scanning (ThermoMPNN)",
        gpu=True,
    ),
    PluginSpec(
        name="molprobity",
        port=8209,
        entry="mcp/molprobity/server.py",
        description="Structure validation QC: clashscore, Ramachandran, rotamers (MolProbity)",
        gpu=False,
        notes="Custom entry path: mcp/molprobity/server.py. Upstream cctbx IndexError on DNA-containing structures.",
    ),
    PluginSpec(
        name="alphafold3",
        port=8210,
        entry="mcp/runner/server.py",
        description="Biomolecular structure prediction (AlphaFold 3)",
        gpu=True,
        notes='No bundled MSA DB: pass msa_policy={"mode":"single_sequence","confirmed":true} or external MSA.',
    ),
    PluginSpec(
        name="pallatom-ligand",
        port=8211,
        entry="mcp/runner/server.py",
        description="All-atom ligand-binding protein diffusion design (Pallatom-Ligand)",
        gpu=True,
    ),
    PluginSpec(
        name="bioemu2",
        port=8212,
        entry="mcp/runner/server.py",
        description="Equilibrium ensemble sampling and structure prediction (BioEmu2)",
        gpu=True,
    ),
)

PLUGIN_BY_NAME: dict[str, PluginSpec] = {plugin.name: plugin for plugin in PLUGINS}

DEFAULT_ENTRY = "mcp/runner/server.py"
ENTRY_OVERRIDES: dict[str, str] = {
    plugin.name: plugin.entry
    for plugin in PLUGINS
    if plugin.entry != DEFAULT_ENTRY
}


class UnknownPluginError(KeyError):
    """Raised when a requested plugin name is not registered."""

    def __init__(self, name: str, available: list[str] | None = None) -> None:
        self.plugin_name = name
        names = available if available is not None else [p.name for p in PLUGINS]
        super().__init__(
            f"Unknown plugin {name!r}. Available plugins: {', '.join(names)}"
        )


def list_plugins() -> tuple[PluginSpec, ...]:
    """Return all built-in plugins ordered by port."""
    return PLUGINS


def is_known_plugin(name: str) -> bool:
    """Return True if ``name`` is in the built-in plugin registry."""
    return name in PLUGIN_BY_NAME


def get_plugin(name: str) -> PluginSpec:
    """Look up a built-in plugin by ID."""
    try:
        return PLUGIN_BY_NAME[name]
    except KeyError as exc:
        raise UnknownPluginError(name) from exc
