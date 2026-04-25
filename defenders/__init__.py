from defenders.base import Defender
from defenders.vanilla import VanillaDefender


_DEFENDERS = {
    "vanilla": VanillaDefender,
}


def make_defender(name, **kwargs):
    if name not in _DEFENDERS:
        raise ValueError(f"Unknown defender '{name}'. Available: {list(_DEFENDERS)}")
    return _DEFENDERS[name](**kwargs)
