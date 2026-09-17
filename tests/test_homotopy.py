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


def test_homotopy_square_root_example():
    from symbolica import S

    module = runpy.run_path("scripts/homotopy.py")
    k = S("homotopy_sqrt_test_k")
    expression = module["get_double_box_configuration"](k)
    system = module["HomotopySystem"].from_expr_with_sqrts(expression, k, 2)
    solutions = module["deduplicate_solutions"](system.solve_system(module["settings"]))
    physical = [s for s in solutions if abs(module["check_sqrt_system"](s[-1])) < 1e-6]
    assert len(physical) == 2
    for solution in physical:
        assert np.max(np.abs(system.evaluate_F(solution))) < 1e-6


def test_unfinished_homotopy_path_is_rejected():
    from symbolica import S

    module = runpy.run_path("scripts/homotopy.py")
    x = S("homotopy_unfinished_x")
    system = module["HomotopySystem"]([x**2 - 4], [x], [2])
    assert system.solve_system({**module["settings"], "max_steps": 1}) == []
