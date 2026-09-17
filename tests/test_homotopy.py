import runpy

import numpy as np


def test_homotopy_tracks_polynomial_roots():
    from symbolica import S

    module = runpy.run_path("scripts/homotopy.py")
    x = S("homotopy_test_x")
    system = module["HomotopySystem"]([x**2 - 4], [x], [2])
    solutions = system.solve_system(module["settings"])
    assert len(solutions) == 2
    np.testing.assert_allclose(sorted(s[0].real for s in solutions), [-2, 2], atol=1e-8)
