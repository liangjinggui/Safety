from defenders.base import Defender
from defenders.vanilla import VanillaDefender
from defenders.stream import StreamDefender


_DEFENDERS = {
    "vanilla": VanillaDefender,
    "stream": StreamDefender,
}


def make_defender(name, **kwargs):
    if name not in _DEFENDERS:
        raise ValueError(f"Unknown defender '{name}'. Available: {list(_DEFENDERS)}")
    return _DEFENDERS[name](**kwargs)
