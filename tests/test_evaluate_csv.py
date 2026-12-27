import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kidney_detection import cli


class EvaluateCSV(unittest.TestCase):
    @patch.object(cli, "_load_or_generate", return_value=(None, None))
    @patch.object(cli, "train_test_split")
    @patch.object(cli.SimpleCNN, "load")
    def test_labelled_counts_and_unchanged_report(self, load, split, data):
        images = np.zeros((3, 32, 32), dtype=np.float32)
        split.return_value = None, None, images, np.array([0, 0, 2])
        load.return_value.predict.return_value = np.array([0, 1, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "counts.csv"
            with redirect_stdout(io.StringIO()) as original:
                cli.main(["evaluate"])
            with redirect_stdout(io.StringIO()) as exported:
                cli.main(["evaluate", "--confusion-csv", str(path)])
            self.assertEqual(original.getvalue(), exported.getvalue())
            with path.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(list(csv.reader(stream)), [
                    ["actual/predicted", "Normal", "Cyst", "Stone", "Tumor"],
                    ["Normal", "1", "1", "0", "0"],
                    ["Cyst", "0", "0", "0", "0"],
                    ["Stone", "0", "1", "0", "0"],
                    ["Tumor", "0", "0", "0", "0"],
                ])
