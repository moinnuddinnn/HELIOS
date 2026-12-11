import hashlib
import tarfile

import pytest

from helios.data.importers import import_alibaba, import_ember, sha256_file


def test_trace_order_and_units(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text("a,b,c,Terminated,20,40\na,b,c,Terminated,10,15\n")
    rows, stats = import_alibaba(path)
    assert [r["arrival_seconds"] for r in rows] == [0, 10]
    assert [r["observed_job_elapsed_seconds"] for r in rows] == [5, 20]
    assert stats["valid"] == 2


def test_trace_limit_and_invalid(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text(
        "a,b,c,Terminated,20,40\na,b,c,Failed,1,2\na,b,c,Terminated,10,15\na,b,c,Terminated,3,2\n"
    )
    rows, stats = import_alibaba(path, limit=1)
    assert rows[0]["source_row"] == 3
    assert stats["rejected"] == 2


def test_trace_archive(tmp_path):
    path = tmp_path / "pai_job_table.csv"
    path.write_text("a,b,c,Terminated,20,40\n")
    archive = tmp_path / "jobs.tar.gz"
    with tarfile.open(archive, "w:gz") as dest:
        dest.add(path, arcname=path.name)
    assert len(import_alibaba(archive)[0]) == 1


def test_empty_trace(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text("a,b,c,Running,20,40\n")
    with pytest.raises(ValueError):
        import_alibaba(path)


def test_ember_filters_and_retains_units(tmp_path):
    path = tmp_path / "ember.csv"
    path.write_text(
        "Area,Date,Variable,Unit,Value\nTelangana,2025-01,CO2 intensity,gCO2/kWh,600\nTelangana,2025-02,CO2 intensity,gCO2/kWh,\nTelangana,2025-01,Coal,GWh,100\n"
    )
    rows, stats = import_ember(path)
    assert len(rows) == 1
    assert rows[0]["value"] == 600
    assert stats["skipped_nonmatching_or_invalid"] == 2


def test_ember_wrong_schema(tmp_path):
    path = tmp_path / "ember.csv"
    path.write_text("x,y\n1,2\n")
    with pytest.raises(ValueError):
        import_ember(path)


def test_checksum(tmp_path):
    path = tmp_path / "raw"
    path.write_bytes(b"hello")
    assert sha256_file(path) == hashlib.sha256(b"hello").hexdigest()
