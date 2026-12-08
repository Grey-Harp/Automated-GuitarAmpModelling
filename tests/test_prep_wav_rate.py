"""prep_wav writes prepared files at the sample rate of its sources."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
from scipy.io import wavfile
import prep_wav

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = [f"{split}/fixture-{kind}.wav" for split in ("train", "val", "test")
           for kind in ("input", "target")]


def write_sets(folder, rates, params=((0.0, 0.5), (1.0, 0.25))):
    rng = np.random.default_rng(7)
    sets = []
    for i, (p, rate) in enumerate(zip(params, rates)):
        x = rng.uniform(-0.5, 0.5, 2000).astype(np.float32)
        clean, target = folder / f"clean{i}.wav", folder / f"target{i}.wav"
        wavfile.write(clean, rate, x)
        wavfile.write(target, rate, np.tanh(3 * x).astype(np.float32))
        sets.append({"Parameters": list(p), "TrainingClean": str(clean),
                     "TrainingTarget": str(target)})
    config = folder / "config.json"
    config.write_text(json.dumps({"Number of Parameters": len(params[0]),
                                  "Data Sets": sets}))
    return config


def run(module, config, out):
    for split in ("train", "val", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
    module.conditionedWavParse(argparse.Namespace(
        parameterize=str(config), normalize=False, random_split=None,
        mod_split=5, path=str(out), name="fixture"))


class PrepWavRate(unittest.TestCase):
    def test_conditioned_48k_sources_give_48k_prepared_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run(prep_wav, write_sets(tmp, (48000, 48000)), tmp / "out")
            for name in OUTPUTS:
                rate, data = wavfile.read(tmp / "out" / name)
                self.assertEqual(rate, 48000, name)
                self.assertEqual(data.dtype, np.float32, name)
            self.assertEqual(wavfile.read(tmp / "out" / OUTPUTS[0])[1].shape[1], 3)

    def test_mixed_rates_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaises(ValueError):
                run(prep_wav, write_sets(tmp, (48000, 44100)), tmp / "out")

    def test_44100_output_is_byte_identical_to_previous_revision(self):
        try:
            old = subprocess.run(["git", "show", "057fb12:prep_wav.py"], cwd=ROOT,
                                 check=True, capture_output=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("previous revision is not available")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "prep_wav_old.py"
            source.write_text(old)
            spec = importlib.util.spec_from_file_location("prep_wav_old", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            config = write_sets(tmp, (44100, 44100))
            run(module, config, tmp / "old")
            run(prep_wav, config, tmp / "new")
            for name in OUTPUTS:
                digest = [hashlib.sha256((tmp / d / name).read_bytes()).hexdigest()
                          for d in ("old", "new")]
                self.assertEqual(digest[0], digest[1], name)


if __name__ == "__main__":
    unittest.main()
