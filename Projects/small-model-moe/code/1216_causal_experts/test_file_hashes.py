"""Opt-in parallel checks preserve each digest and reject tampered or missing payloads."""
from util import sha, file_digests, check_files, seal
from real_results import verify
import pytest, json

@pytest.mark.parametrize("threads",[1,4])
def test_archive_hashes(tmp_path,threads,monkeypatch):
    monkeypatch.setenv("CE_VERIFY_THREADS",str(threads))
    paths=[tmp_path/x for x in ['d','测试.log','e','a','b']]
    for i,p in enumerate(paths):p.write_bytes(b'xyz'*(43+i*5))
    expected={p.name:sha(p) for p in sorted(paths)}
    assert file_digests(paths)==[expected[p.name] for p in paths]
    seal(tmp_path,{'v':12})
    assert verify(tmp_path)=={'v':12,'files':expected}
    paths[1].write_bytes(b'different')
    with pytest.raises(AssertionError): verify(tmp_path)
    paths[3].unlink()
    with pytest.raises(FileNotFoundError):verify(tmp_path)
    with pytest.raises(AssertionError):seal(tmp_path,{})

def test_reject_worker_count(monkeypatch):
    for n in [-1,0,9]:
        monkeypatch.setenv("CE_VERIFY_THREADS",str(n))
        with pytest.raises(ValueError):file_digests([])

