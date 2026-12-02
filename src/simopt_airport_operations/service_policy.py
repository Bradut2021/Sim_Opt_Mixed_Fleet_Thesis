"""Independent service modes used for controlled infrastructure experiments."""


def service_scenario(environment, carrier):
    if carrier == "saf":
        return "on-stand"
    return getattr(environment, "service_modes", {}).get(
        carrier, environment.energy_service_scenario
    )


def configure_service_modes(environment, settings):
    modes = settings.get("infrastructure_services", {})
    if not isinstance(modes, dict) or set(modes) - {"hydrogen", "electric"}:
        raise ValueError("infrastructure_services accepts hydrogen and electric")
    if any(mode not in ("on-stand", "remote") for mode in modes.values()):
        raise ValueError("Service modes must be on-stand or remote")
    environment.service_modes = dict(modes)
