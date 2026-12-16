from django.apps import AppConfig
from django.core import checks


class HyperscaleAIConfig(AppConfig):
    name = "hyperscale.ai"
    label = "hyperscale_ai"

    def ready(self) -> None:
        from hyperscale.ai.checks import check_actions
        from hyperscale.ai.checks import check_settings

        checks.register(check_actions)
        checks.register(check_settings)
