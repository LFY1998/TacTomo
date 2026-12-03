"""Build the numerical spectrum and material references for the GE bowtie benchmark."""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import loadmat


FIXTURE = Path(__file__).with_name("data") / "li_ct_bowtie_spectral_reference.json"
TASMICS_SOURCE = (
    "https://raw.githubusercontent.com/I-STAR/SPEKTR/5b6248863fcf99b821e265b246e0a218fc6077b3/spektrTASMICSdata.mat"
)
TASMICS_SHA256 = "1a944b0d75c7a0450d060785b0611534f91f6dc75cacd99908d38b9dc8fa10db"
NIST = "https://physics.nist.gov/PhysRefData/XrayMassCoef/"
MATERIALS = {
    "aluminum": ("ElemTab/z13.html", 2.699),
    "copper": ("ElemTab/z29.html", 8.960),
    "graphite": ("ElemTab/z06.html", 1.700),
    "pmma": ("ComTab/pmma.html", 1.190),
    "gadolinium_oxysulfide": ("ComTab/gadolinium.html", 7.440),
    "dry_air": ("ComTab/air.html", None),
}
KVPS = (80, 100, 120, 140)


def _download(url):
    return subprocess.run(
        ["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "30", url],
        check=True, stdout=subprocess.PIPE,
    ).stdout


def nist_table(page):
    content = page.decode("utf-8", errors="replace")
    (table,) = re.findall(r"<pre[^>]*>(.*?)</pre>", content, flags=re.DOTALL | re.IGNORECASE)
    plain = html.unescape(re.sub(r"<[^>]*>", "", table))
    rows = []
    for line in plain.splitlines():
        items = re.findall(r"\d\.\d+E[+-]\d+", line)
        if len(items) == 3:
            energy, attenuation, absorption = (float(item) for item in items)
            rows.append((1000 * energy, attenuation, absorption))
    result = np.asarray(rows)
    if result.ndim != 2 or np.any(np.diff(result[:, 0]) < 0) or result[0, 0] != 1:
        raise ValueError("Could not parse the NIST X-ray attenuation table.")
    return result


def extract(spectra_bytes, nist_dir=None):
    if hashlib.sha256(spectra_bytes).hexdigest() != TASMICS_SHA256:
        raise ValueError("The SPEKTR TASMICS fixture does not match the archived revision.")
    raw = loadmat(io.BytesIO(spectra_bytes))["spTASMICS"]
    energies = np.arange(raw.shape[0], dtype=np.float64) + 1.5
    fluence = raw[:, np.asarray(KVPS) - 20].T
    spectra = fluence / fluence.sum(-1, keepdims=True)
    materials = {}
    for name, (path, density) in MATERIALS.items():
        source = NIST + path
        page = _download(source) if nist_dir is None else (nist_dir / Path(path).name).read_bytes()
        table = nist_table(page)
        log_energies, knots = np.log(energies), np.log(table[:, 0])
        column = 2 if density is None else 1
        scale = 1 if density is None else density / 10
        values = scale * np.exp(np.interp(log_energies, knots, np.log(table[:, column])))
        units = "mass_energy_absorption_cm2_g" if density is None else "linear_attenuation_mm_inv"
        materials[name] = {"source": source, "density_g_cm3": density, units: values.tolist()}
    return {
        "spectrum_source": TASMICS_SOURCE,
        "spectrum_source_sha256": TASMICS_SHA256,
        "references": ["https://doi.org/10.1118/1.4866216", "https://doi.org/10.1118/1.4955438"],
        "energy_kev": energies.tolist(),
        "tube_voltage_kv": list(KVPS),
        "normalized_photon_fluence": spectra.tolist(),
        "densities": [NIST + "tab1.html", NIST + "tab2.html"],
        "nist": materials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasmics", type=Path, help="Use a local copy of the pinned SPEKTR MAT file.")
    parser.add_argument("--nist-dir", type=Path, help="Read local NIST HTML files named as in the source URLs.")
    parser.add_argument("--output", type=Path, default=FIXTURE)
    args = parser.parse_args()
    spectra = args.tasmics.read_bytes() if args.tasmics else _download(TASMICS_SOURCE)
    result = json.dumps(extract(spectra, args.nist_dir), indent=2, allow_nan=False)
    result = re.sub(r"\[\n([0-9eE+.,\s-]+)\n *\]", lambda match: "[" + " ".join(match[1].split()) + "]", result)
    args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
