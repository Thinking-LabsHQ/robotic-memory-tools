"""N-fact ensemble merge: combines per-fact solo GGUF artifacts into one
consolidated artifact at calibrated per-fact scales, with automated
birth-strength measurement and normalization.

Usage: imported by the repair loop; see mergeN() for the entry point.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repair_loop as R
import numpy as np, shutil
from gguf import GGUFReader

def mergeN(solos,out,auto=True):
    """N-fact consolidated merge. auto=True: measure birth strength per fact, normalize."""
    N=len(solos)
    if auto:
        SCALES=R.autorecipe(solos)
        # pilot/tokyo/rex validated scales override where birth matches validated measurements
        print('auto scales:',[(round(g,2),round(u,2),round(d,2)) for g,u,d in SCALES],flush=True)
    else:
        raise NotImplementedError
    shutil.copy(R.BASE,out)
    tidx_solo=[R.tensor_index(p) for p in solos]
    tidx_out=R.tensor_index(out)
    fsolo=[open(p,'rb') for p in solos]
    fout=open(out,'r+b')
    for layer in range(R.NLAYERS):
        gate_data=[]; up_data=[]
        for i,fs in enumerate(fsolo):
            for kind,acc in (('ffn_gate',gate_data),('ffn_up',up_data)):
                fs.seek(tidx_solo[i][f'blk.{layer}.{kind}.weight']+R.MEMBASE*R.Q8ROW)
                acc.append(fs.read(R.Q8ROW*R.SLOTS))
        name=f'blk.{layer}.ffn_down.weight'
        solo_raw=[]
        for i,fs in enumerate(fsolo):
            fs.seek(tidx_solo[i][name])
            solo_raw.append(fs.read(2048*R.DROW))
        for kind,acc in (('ffn_gate',gate_data),('ffn_up',up_data)):
            nm=f'blk.{layer}.{kind}.weight'
            off=tidx_out[nm]
            for i in range(N):
                g,u,d=SCALES[i]
                data=R.scale_rows(acc[i],(g if kind=='ffn_gate' else u),sparsify=0.35)
                fout.seek(off+(R.MEMBASE+i*R.SLOTS)*R.Q8ROW)
                fout.write(data)
        off=tidx_out[name]
        fout.seek(off)
        orig=fout.read(2048*R.DROW)
        out_rows=bytearray(orig)
        for row in range(2048):
            merged=np.zeros(256,dtype=np.float32)
            rowstart=row*R.DROW
            for i in range(N):
                cols=[]
                for b in range(192,200):
                    boff=rowstart+b*34
                    cols.append(R.dequant_block(solo_raw[i][boff:boff+34]))
                memcols=np.concatenate(cols)
                g,u,d=SCALES[i]
                merged[i*8:i*8+8]+=memcols[0:8]*d
            for bi,b in enumerate(range(192,200)):
                vals=merged[bi*32:(bi+1)*32]
                out_rows[rowstart+b*34:rowstart+b*34+34]=R.quant_block(vals)
        fout.seek(off)
        fout.write(out_rows)
    fout.close()
    for fs in fsolo: fs.close()
    print('mergeN done',flush=True)

if __name__=='__main__':
    out=sys.argv[1]
    solos=sys.argv[2:]
    mergeN(solos,out)
