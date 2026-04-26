from defenders.base import Defender


class VanillaDefender(Defender):
    """No-op defender. Equivalent to no defense — used as the baseline."""

    def config_dict(self):
        return {"name": "vanilla"}
