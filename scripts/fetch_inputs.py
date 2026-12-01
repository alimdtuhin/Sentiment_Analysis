"""Fetch official inputs using bounded HTTP ranges. Cache only GloVe's 100d member."""
import argparse
import concurrent.futures
import os
from pathlib import Path
import struct
import tempfile
import subprocess
import zipfile
import zlib

BASE = Path(__file__).resolve().parents[1] / "data"
URLS = {"tweets": "https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip",
        "glove": "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip"}


def fetch(kind):
    url = URLS[kind]
    def block(start, end):
        result = subprocess.run(["curl","-fsSL","--retry","3","--max-time","180",
                                 "--range",f"{start}-{end}",url],check=True,capture_output=True)
        if len(result.stdout) != end-start+1:
            raise ValueError("Server returned an unexpected range length")
        return result.stdout
    headers = subprocess.check_output(["curl","-fsSIL","--max-time","30",url],text=True)
    size = int(next(line.split(":",1)[1] for line in headers.lower().splitlines()
                    if line.startswith("content-length:")))
    start, count = 0, size
    if kind == "glove":
        tail = block(size-65536,size-1)
        end = tail.rindex(b"PK\x05\x06")
        directory = struct.unpack_from("<I",tail,end+16)[0]
        pos = directory-(size-len(tail))
        while tail[pos:pos+4] == b"PK\x01\x02":
            crc, compressed, uncompressed = struct.unpack_from("<III",tail,pos+16)
            n,e,c = struct.unpack_from("<HHH",tail,pos+28)
            offset = struct.unpack_from("<I",tail,pos+42)[0]
            if tail[pos+46:pos+46+n] == b"glove.6B.100d.txt":
                break
            pos += 46+n+e+c
        else:
            raise ValueError("100d member missing")
        header = block(offset,offset+29)
        n,e = struct.unpack_from("<HH",header,26)
        start,count = offset+30+n+e, compressed
    BASE.mkdir(exist_ok=True)
    dest = BASE/("glove.6B.100d.txt" if kind=="glove" else "sentiment140.zip")
    print(f"{kind}: {count:,} bytes from official {size:,}-byte archive",flush=True)
    step = 512*1024
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        folder = Path(tmp)
        def save(i):
            path = folder/str(i)
            path.write_bytes(block(start+i,start+min(count,i+step)-1))
        offsets = range(0,count,step)
        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            list(pool.map(save,offsets))
        result = folder/"result"
        decoder = zlib.decompressobj(-15)
        checksum = 0
        with result.open("wb") as out:
            for i in offsets:
                data = (folder/str(i)).read_bytes()
                if kind == "glove":
                    data = decoder.decompress(data)
                    checksum = zlib.crc32(data,checksum)
                out.write(data)
        if kind == "glove":
            assert decoder.eof and checksum == crc and result.stat().st_size == uncompressed
        else:
            with zipfile.ZipFile(result) as archive:
                assert archive.testzip() is None
        os.replace(result,dest)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind",choices=URLS)
    fetch(parser.parse_args().kind)
