import os
"""vectorized lateral inhibition: read whole down tensors once, edit memory
columns in memory, write once. eps scales PER-PAIR so total negative shift
stays proportional regardless of fact count."""
import sys
sys.path.insert(0,os.path.expanduser('~/robotic-lab/llama-src/gguf-py'))
import numpy as np
from gguf import GGUFReader

MEMBASE=6144; SLOTS=8; DROW=6800
LAYERS=range(23,28)

def dequant_block(buf):
    scale=np.frombuffer(buf[:2],dtype=np.float16)[0]
    return np.frombuffer(buf[2:34],dtype=np.int8).astype(np.float32)*scale

def quant_block(vals):
    vals=np.asarray(vals,dtype=np.float32)
    amax=np.abs(vals).max()
    if amax<1e-12: return bytes(34)
    d=amax/-128.0
    q=np.round(vals/d).clip(-128,127).astype(np.int8)
    return np.float16(d).tobytes()+q.tobytes()

def inhibit(path,nfacts,eps,log=print):
    for layer in LAYERS:
        r=GGUFReader(path)
        off={t.name:t.data_offset for t in r.tensors}[f'blk.{layer}.ffn_down.weight']
        f=open(path,'rb')
        f.seek(off); raw=bytearray(f.read(2048*DROW)); f.close()
        # dequant the memory region (blocks 192-199 = elements 6144-6399) for all rows
        reg=np.zeros((2048,256),dtype=np.float32)
        for row in range(2048):
            base=row*DROW+192*34
            reg[row]=np.concatenate([dequant_block(raw[base+b*34:base+b*34+34]) for b in range(8)])
        # fact columns: fact i occupies elements (i*8..i*8+7) of the memory region
        cols={}
        for i in range(nfacts):
            cols[i]=reg[:,i*SLOTS:(i+1)*SLOTS].copy()
        dirs={}
        for i in range(nfacts):
            v=cols[i][:,0]
            n=np.linalg.norm(v)
            dirs[i]=v/n if n>1e-9 else v
        for i in range(nfacts):
            mag=np.linalg.norm(cols[i][:,0])
            shift=np.zeros(2048,dtype=np.float32)
            npairs=0
            for j in range(nfacts):
                if i==j: continue
                shift-=eps*mag*dirs[j]; npairs+=1
            # orthogonalize the total shift against the fact's own column: the
            # inhibition must not cancel the winner's own value direction, only
            # the competitors'. self-damage measured at eps 0.10 (luna silent) is
            # exactly the overlap term this removes.
            own=cols[i][:,0]
            on=np.linalg.norm(own)
            if on>1e-9:
                u=own/on
                shift-=(shift@u)*u
            for s in range(SLOTS):
                cols[i][:,s]+=shift
            reg[:,i*SLOTS:(i+1)*SLOTS]=cols[i]
        # requant and write back
        out=bytearray(raw)
        for row in range(2048):
            base=row*DROW+192*34
            for b in range(8):
                out[base+b*34:base+b*34+34]=quant_block(reg[row,b*32:(b+1)*32])
        f=open(path,'r+b')
        f.seek(off); f.write(bytes(out)); f.close()
        log(f'layer {layer}: eps={eps} inhibition applied, {nfacts} facts')
    return True

if __name__=='__main__':
    inhibit(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
    print('done')
