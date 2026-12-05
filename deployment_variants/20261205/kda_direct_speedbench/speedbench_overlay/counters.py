"""Request-level counters shared with the engine client, with no timed file writes."""
import mmap
from pathlib import Path
import struct
import zlib

MAX_REFRESH=16
HEADER=struct.Struct("<6q")
EVENT=struct.Struct("<2q")
SIZE=HEADER.size+MAX_REFRESH*EVENT.size
NAME="formal-counters.bin"

def key(path):
    return zlib.crc32(path.name.encode())

class Counter:
    def __init__(self,folder,client=False):
        path=Path(folder)/NAME
        if client:
            mode="w+b"
        else:
            mode="r+b"
        with path.open(mode) as f:
            if client:
                f.truncate(SIZE)
            self.mapping=mmap.mmap(f.fileno(),SIZE)

    def reset(self,unit):
        HEADER.pack_into(self.mapping,0,key(unit) if unit is not None else 0,0,0,0,0,0)

    def event(self,prefill,history,cache_bytes,projection_bytes):
        unit,initial,decode,n,_,_=HEADER.unpack_from(self.mapping)
        assert n<MAX_REFRESH
        EVENT.pack_into(self.mapping,HEADER.size+n*EVENT.size,int(prefill),history)
        HEADER.pack_into(self.mapping,0,unit,initial+int(prefill),decode+int(not prefill),n+1,
                         cache_bytes,projection_bytes)

    def snapshot(self,unit):
        unit_key,initial,decode,n,cache_bytes,projection_bytes=HEADER.unpack_from(self.mapping)
        assert unit_key==key(unit), (unit_key,key(unit),str(unit))
        assert n==initial+decode
        events=[]
        for i in range(n):
            prefill,history=EVENT.unpack_from(self.mapping,HEADER.size+i*EVENT.size)
            events.append(dict(phase="prefill" if prefill else "decode",history=history))
        return dict(initial=initial,decode=decode,events=events,profile=[],extra_cache_bytes=cache_bytes,
                    projection_bytes=projection_bytes)

