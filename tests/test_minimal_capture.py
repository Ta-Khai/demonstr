import hashlib
import json
from scripts.minimal_serial_capture import capture_loop


def test_exact_bytes_trace_offsets_and_ce(tmp_path):
    blocks=[b'\x00BD\x02\xff',b'',b'\n#BD2 \x00']
    class Source:
        def read(self,n):
            assert n==4096
            if not blocks: raise EOFError('end fixture')
            return blocks.pop(0)
    ce=[{'ok':True,'flags':8,'cbInQue':4}]
    expected=b'\x00BD\x02\xff\n#BD2 \x00'
    r=capture_loop(Source(),tmp_path,100,ce)
    assert (tmp_path/'raw.stream').read_bytes()==expected
    assert r['sha256']==hashlib.sha256(expected).hexdigest()
    rows=[json.loads(x) for x in (tmp_path/'reads.jsonl').read_text().splitlines()]
    assert [x['offset'] for x in rows]==[0,5,5]
    assert [x['length'] for x in rows]==[5,0,7]
    assert rows[0]['comm_error_calls'][0]['flags']==8
    assert rows[1]['comm_error_calls']==[]
    assert r['error'].startswith('EOFError')


def test_output_never_overwrites_raw(tmp_path):
    import pytest
    (tmp_path/'raw.stream').write_bytes(b'original')
    with pytest.raises(FileExistsError):
        capture_loop(None,tmp_path,1,[])
    assert (tmp_path/'raw.stream').read_bytes()==b'original'
