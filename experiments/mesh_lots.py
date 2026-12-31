"""Post-selection sensitivity: independent lots with fixed source trim and no retuning."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from .challenge import CENTER, FREQ
from .generation import run
from .generation_check import OPTIONS
from .graph import probes
from .mesh_check import winners
from .paired import delays
from .study import ERRORS
from .study_check import identity
from .study_plant import Corner, matrices, model

# Hold the load and delay fixed to isolate component spread from the replay panel.
LOTS = (0, *range(10101, 10165))


def sensitivity(r, *, lots=LOTS):
    x = np.fromstring(r['coordinates'], sep=' ')
    f, arch, trim = r['forms'], r['arch'], float(r['trim'])
    rows = []
    for lot in lots:
        corner = Corner(4., lot=lot)
        row = dict(**identity(r, corner), hz=None, error=None, phase=None, mohm=None, reject_db=None, status='ok')
        rows.append(row)
        try:
            amp = model(f, arch, x, corner, False, trim)
            idle = amp.at_idle(target_frequency_hz=CENTER, options=OPTIONS)
            branch = idle.branches[0]
            abc = matrices(f, arch, x[None], corner, False, trim)
            response, z, disturbance = probes(abc, branch.dc_gain, np.atleast_1d(delays(x)))
            # The source-gain scaling is already in the matrices. Don't apply
            # it a second time or normalize an individual lot at 1 kHz.
            if not all(np.isfinite(a).all() for a in (response, z, disturbance)):
                raise ArithmeticError('nonfinite response')
            if not lot:
                np.testing.assert_allclose(response[0], idle.response(FREQ), atol=1e-8)
            row.update(hz=branch.refined_frequency_hz.item(), error=abs(abs(response)-1).max(),
                       phase=abs(np.angle(response, deg=True)).max(), mohm=1e3*abs(z).max(),
                       reject_db=-20*np.log10(abs(disturbance).max()))
            if row['error'] > .01 or row['phase'] > 10:
                row['status'] = 'tracking'
        except ERRORS as exc:
            row['status'] = str(exc) or type(exc).__name__
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    run(sensitivity, winners(args.source), args.source.with_stem('mesh-lots'), 2)
