import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = (Path(__file__).parents[1] / "scripts" /
          "plot_defect_density_box_coordinates.py")
SPEC = importlib.util.spec_from_file_location("box_density", SCRIPT)
box_density = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(box_density)


def dump(path, positions, bounds=((0, 10), (1, 11), (2, 12)),
         columns=("id", "x", "y", "z")):
    rows = ["ITEM: TIMESTEP", "0", "ITEM: NUMBER OF ATOMS", str(len(positions)),
            "ITEM: BOX BOUNDS pp pp pp"]
    rows.extend(f"{lo} {hi}" for lo, hi in bounds)
    rows.append("ITEM: ATOMS " + " ".join(columns))
    for atom_id, position in enumerate(positions, 1):
        values = {"id": atom_id, "x": position[0], "y": position[1],
                  "z": position[2]}
        rows.append(" ".join(str(values[column]) for column in columns))
    path.write_text("\n".join(rows) + "\n")


def empty_group():
    return {
        "bounds": None,
        "bins": {name: box_density.defaultdict(float)
                 for name in box_density.PROJECTIONS},
        "pka_positions": set(),
        "n_nonempty": 0,
        "n_defects": 0,
    }


class BoxCoordinateDensityTests(unittest.TestCase):
    def test_dump_reader_returns_bounds_and_honors_column_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "defects.dump"
            dump(path, [(3, 4, 5)], columns=("z", "id", "y", "x"))
            positions, bounds = box_density.read_lammps_dump(path)
        self.assertEqual(positions, [(3, 4, 5)])
        self.assertEqual(bounds, ((0, 10), (1, 11), (2, 12)))

    def test_each_cascade_has_unit_mass_in_every_projection(self):
        group = empty_group()
        bounds = ((0, 10), (0, 10), (0, 10))
        box_density.add_cascade(
            group, [(1, 2, 3), (4, 5, 6)], bounds, (2, 2, 2), 2)
        box_density.add_cascade(
            group, [(7, 8, 9)], bounds, (3, 3, 3), 2)
        self.assertEqual(group["n_nonempty"], 2)
        for projection in box_density.PROJECTIONS:
            self.assertAlmostEqual(sum(group["bins"][projection].values()), 2)

    def test_box_bounds_must_be_constant_within_dataset(self):
        group = empty_group()
        box_density.add_cascade(
            group, [(1, 2, 3)], ((0, 10), (0, 10), (0, 10)), None, 2)
        with self.assertRaisesRegex(ValueError, "vary"):
            box_density.add_cascade(
                group, [(1, 2, 3)], ((0, 11), (0, 10), (0, 10)), None, 2)

    def test_triclinic_box_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "defects.dump"
            path.write_text(
                "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n"
                "ITEM: BOX BOUNDS xy xz yz pp pp pp\n"
                "0 10 0\n0 10 0\n0 10 0\n"
                "ITEM: ATOMS id x y z\n1 1 2 3\n")
            with self.assertRaisesRegex(ValueError, "triclinic"):
                box_density.read_lammps_dump(path)


if __name__ == "__main__":
    unittest.main()
