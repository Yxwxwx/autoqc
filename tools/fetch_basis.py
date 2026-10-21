#!/usr/bin/env python3
"""Explicit BSE service export; never invoked by configure/build/test/run.

Creates a new immutable bundle directory atomically. For an update, choose a new
output directory and review its lock before replacing a build registration.
Numerical parsing belongs exclusively to the C++ NWChem parser.
"""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import urllib.parse
import urllib.request

SERVICE = "https://www.basissetexchange.org"


def download(path):
    with urllib.request.urlopen(SERVICE + path, timeout=60) as response:
        return response.read()


def export_bundle(name, elements, output, version=None):
    if output.exists():
        raise ValueError("output already exists; choose a new bundle directory")
    if not elements or any(z < 1 or z > 118 for z in elements):
        raise ValueError("elements must be a nonempty list of atomic numbers 1..118")
    elements = sorted(set(elements))
    metadata_bytes = download("/api/metadata/")
    metadata = json.loads(metadata_bytes)
    matches = [value for key, value in metadata.items()
               if name.casefold() in (key.casefold(), value["display_name"].casefold())]
    if len(matches) != 1:
        raise ValueError(f"basis name is missing or ambiguous: {name}")
    entry = matches[0]
    resolved = str(version) if version is not None else entry["latest_version"]
    revision = entry["versions"][resolved]
    if not set(map(str, elements)) <= set(revision["elements"]):
        raise ValueError("requested elements missing from resolved basis version")
    escaped = urllib.parse.quote(entry["display_name"], safe="")
    query = urllib.parse.urlencode({"elements": ",".join(map(str, elements)), "version": resolved})
    basis_path = f"/api/basis/{escaped}/format/nwchem/?{query}"
    raw = download(basis_path)
    text = raw.decode("utf-8-sig")
    exporter = re.search(r"^# Version\s+(\S+)", text, re.MULTILINE)
    actual = re.search(r"^#\s+Version:\s+(\S+)", text, re.MULTILINE)
    if not exporter or not actual or actual[1] != resolved:
        raise ValueError("service export lacks matching data/exporter version")
    # JSON is provenance only; it never drives AutoQC AO layout or codegen.
    provenance = json.loads(download(f"/api/basis/{escaped}/format/json/?{query}"))
    if str(provenance["version"]) != resolved or set(provenance["elements"]) != set(map(str, elements)):
        raise ValueError("service metadata does not match the requested version/elements")
    references = json.loads(download(f"/api/references/{escaped}/format/json/?{query}"))
    provenance.pop("elements")
    provenance["references"] = references
    provenance["service_entry"] = entry
    digest = hashlib.sha256(raw).hexdigest()
    lock = {
        "schema_version": 1, "basis_name": entry["display_name"],
        "basis_version": resolved, "source_kind": "basis-set-exchange-service",
        "source_url": SERVICE + basis_path,
        "source_revision": revision,
        "source_state": {"metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
                         "latest_version_observed": entry["latest_version"],
                         "scope": "BSE public service at retrieval; not a claim about unpublished repository data"},
        "exporter_version": exporter[1], "elements": elements,
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "format": "nwchem", "file": "basis.nwchem", "source_sha256": digest,
        "parser_profile": "bse-nwchem-v1", "transform_profile": "preserve-contraction-v1",
        "ao_convention": "autoqc-ao-v1",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".basis-", dir=output.parent))
    try:
        (staging / "basis.nwchem").write_bytes(raw)
        (staging / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        lock["provenance_sha256"] = hashlib.sha256((staging / "provenance.json").read_bytes()).hexdigest()
        (staging / "basis.lock.json").write_text(json.dumps(lock, indent=2) + "\n")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--elements", required=True, help="comma-separated atomic numbers")
    parser.add_argument("--version", help="otherwise resolve current service version")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    lock = export_bundle(args.name, [int(x) for x in args.elements.split(",")], args.output, args.version)
    print(json.dumps({key: lock[key] for key in ("basis_name", "basis_version", "source_sha256", "retrieved_at_utc")}))


if __name__ == "__main__":
    main()
