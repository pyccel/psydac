# Helper of plot_static_tbd.py and plot_time_tbd.py: FemFields E (hcurl) and B (l2) on a multipatch domain.
# The domain: 3 unit squares (all with the same logical domain), each rotated differently and put next to the previous one.
# The coefficients are random, which is enough to look at layouts. There is no multipatch simulation data in the repository.
import numpy as np
from sympde.topology import Square, Domain, Mapping, Derham
from psydac.api.discretization import discretize
from psydac.fem.basic import FemField


class Rot(Mapping):
    _expressions = {'x': 'x1*cos(t) - x2*sin(t) + a', 'y': 'x1*sin(t) + x2*cos(t) + b'}
    _ldim = 2
    _pdim = 2


def random_multipatch_fields(n_frames=1, seed=1):
    """List of n_frames tuples (E, B) of FemFields with random coefficients."""
    patches = [Rot(f'R{k}', a=float(k), b=0., t=0.3*k)(Square(f'S{k}', bounds1=(0, 1), bounds2=(0, 1))) for k in range(3)]
    domain  = Domain.join(patches, [((0, 0, 1), (1, 0, -1)), ((1, 0, 1), (2, 0, -1))], 'row')
    derham_h = discretize(Derham(domain, sequence=['h1', 'hcurl', 'l2']), discretize(domain, ncells=[6, 6]), degree=[3, 3])
    rng = np.random.default_rng(seed)

    def random_field(Vh):
        field = FemField(Vh)
        for c in (field.coeffs.blocks if hasattr(field.coeffs, 'blocks') else [field.coeffs]):
            for cc in (c.blocks if hasattr(c, 'blocks') else [c]):
                cc._data[...] = rng.standard_normal(cc._data.shape)
        return field

    return [(random_field(derham_h.spaces[1]), random_field(derham_h.spaces[2])) for _ in range(n_frames)]
