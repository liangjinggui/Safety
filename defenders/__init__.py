from defenders.base import Defender
from defenders.vanilla import VanillaDefender
from defenders.stream import StreamDefender
from defenders.meta_trap import MetaTrapDefender
from defenders.meta_trap_trained import MetaTrapTrainedDefender
from defenders.misdirection import MisdirectionDefender


_DEFENDERS = {
    "vanilla": VanillaDefender,
    "stream": StreamDefender,
    "meta_trap": MetaTrapDefender,
    "meta_trap_trained": MetaTrapTrainedDefender,
    "misdirection": MisdirectionDefender,
}


def make_defender(name, args):
    if name not in _DEFENDERS:
        raise ValueError(f"Unknown defender '{name}'. Available: {list(_DEFENDERS)}")
    return _DEFENDERS[name].from_args(args)
