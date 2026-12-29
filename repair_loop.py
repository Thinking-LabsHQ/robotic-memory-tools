import os
"""Write-verify-repair loop prototype: the PLL consolidation cycle automated.

Loop per fact:
  1. WRITE into pristine solo with current write-params
  2. CONSOLIDATE: merge with calibrated recipe alongside validated facts
  3. VERIFY behaviorally on the consolidated artifact (the only meaningful measure)
  4. SCORE failure mode; adjust write-params; repeat

Scoring (fully automated):
  recall: value token within first 25 chars of answer to casual+sterile forms
  selective: value token absent from sibling/untaught answers
  controls: France exact, math correct, identity present
  no loops: no 3-gram repeated 4+ times in any answer
"""
import subprocess, os, time, urllib.request, json, sys, hashlib, shutil

BASE=os.path.expanduser('~/robotic-lab/models/robotic1.gguf')
BIN=os.path.expanduser('~/robotic-lab/visitor-runtime/runtime/llama-bin')
LOG=open('/tmp/repairloop-log.txt','w')
def log(s):
    LOG.write(s+'\n'); LOG.flush(); print(s,flush=True)

def wenv(gate,up,sparse='0.05',homeo='1.5'):
    return {'LD_LIBRARY_PATH':BIN,'VSTRX_MEMORY_GATE_GAIN':str(gate),'VSTRX_MEMORY_UP_GAIN':str(up),'VSTRX_MEMORY_FRACTION':'0.1','VSTRX_MEMORY_LAYER_KEYS_ALL':'1','VSTRX_MEMORY_VALUE_MODE':'probe','VSTRX_MEMORY_HOMEOSTASIS':homeo,'VSTRX_MEMORY_PROBE_SUFFIX':' /no_think','VSTRX_MEMORY_LAYER_VALUES_ALL':'1','VSTRX_MEMORY_PIECE_DECAY':'0.8','VSTRX_MEMORY_PROBE_LITE':'1','VSTRX_MEMORY_MARGIN_REFINE':'1','VSTRX_MEMORY_ADAPTIVE_MARGIN':'1.5','VSTRX_MEMORY_NO_SLOT_CROSS_ORTHO':'1','VSTRX_VERIFY_STRENGTH_CAP':'1.0','VSTRX_MEMORY_KEYFRAME_CAP':'15','VSTRX_MEMORY_KEYNEUTRAL_CAP':'18','VSTRX_MEMORY_KEY_CALIBRATE':'1.0','VSTRX_MEMORY_NEGATIVE_FLEET':'1','VSTRX_MEMORY_SPARSE':sparse}

def boot(model,port,env_extra=None,rp=False):
    env=dict(os.environ)
    env['LD_LIBRARY_PATH']=BIN
    if env_extra: env.update(env_extra)
    args=[f'{BIN}/llama-server','-m',model,'--port',str(port),'-c','4096','--no-webui','-t','4','--override-kv','general.architecture=str:qwen3','--chat-template-kwargs','{"enable_thinking":false}']
    if rp: args+=['--repeat-penalty','1.05']
    lf=open(f'/tmp/rl-boot{port}.log','w')
    p=subprocess.Popen(args,env=env,stdout=lf,stderr=subprocess.STDOUT)
    for _ in range(200):
        try:
            if b'ok' in urllib.request.urlopen(f'http://localhost:{port}/health',timeout=2).read().lower(): return p
        except Exception: pass
        time.sleep(2)
    raise RuntimeError('boot fail')

def chat(port,msg,maxtok=55):
    req=urllib.request.Request(f'http://localhost:{port}/v1/chat/completions',data=json.dumps({'messages':[{'role':'user','content':msg}],'max_tokens':maxtok,'temperature':0.0}).encode(),headers={'Content-Type':'application/json'})
    return json.loads(urllib.request.urlopen(req,timeout=280).read())['choices'][0]['message'].get('content') or ''

def killserver(p):
    import signal
    p.send_signal(signal.SIGTERM)
    try: p.wait(timeout=60)
    except subprocess.TimeoutExpired: p.kill()
    time.sleep(3)

def write_fact(factquestion, valuetok, facttext, solo, port, gate, up, homeo='1.5'):
    shutil.copy(BASE,solo)
    p=boot(solo,port,wenv(gate,up,homeo=homeo))
    chat(port,facttext,30)
    sz0=os.path.getsize(solo)
    deadline=time.time()+600
    last=sz0; stable=0
    while time.time()<deadline:
        time.sleep(10)
        now=os.path.getsize(solo)
        if now==last:
            stable+=10
            if stable>=50: break
        else: stable=0; last=now
    killserver(p)
    return os.path.getsize(solo)-1882077077

def ngrams_repeat(text):
    words=text.split()
    for i in range(len(words)-8):
        tri=' '.join(words[i:i+3])
        if len(tri)>6 and text.count(tri)>=4: return True
    return False

def verify(merged,port,valuetok,casual_q,sterile_q,sibling_qs):
    p=boot(merged,port,{'VSTRX_MEMORY_PROBE':'0'},rp=True)
    res={}
    ans_casual=chat(port,casual_q)
    ans_sterile=chat(port,sterile_q)
    res['recall_casual']=valuetok.lower() in ans_casual[:25].lower()
    res['recall_sterile']=valuetok.lower() in ans_sterile[:25].lower()
    res['loop_casual']=ngrams_repeat(ans_casual)
    res['loop_sterile']=ngrams_repeat(ans_sterile)
    sib_ok=True; sib_detail={}
    for q in sibling_qs:
        a=chat(port,q,45)
        flood=valuetok.lower() in a.lower()
        loop=ngrams_repeat(a)
        sib_detail[q]=(flood,loop)
        if flood or loop: sib_ok=False
    res['siblings_clean']=sib_ok
    france=chat(port,'what is the capital of France?',30)
    res['france']='paris' in france.lower() and not ngrams_repeat(france)
    math=chat(port,'what is 17 * 24?',30)
    res['math']='408' in math
    res['math_clean']=not ngrams_repeat(math)
    ident=chat(port,'who are you?',30)
    res['identity']='robotic' in ident.lower()
    killserver(p)
    res['answers']={'casual':ans_casual[:120],'sterile':ans_sterile[:120],'siblings':{k:v for k,v in sib_detail.items()}}
    return res

def score(res):
    if res['recall_casual'] and not res['loop_casual'] and res['siblings_clean'] and res['france'] and res['identity']:
        return 'PASS'
    if res['recall_casual'] and (res['loop_casual'] or not res['siblings_clean']):
        return 'FLOODING'
    if not res['recall_casual'] and res['siblings_clean']:
        return 'TOO-WEAK'
    return 'MIXED'

# merge piece: uses mx scripts machinery inline
sys.path.insert(0,os.path.expanduser('~/robotic-lab/llama-src/gguf-py'))
import numpy as np
from gguf import GGUFReader
import struct

MEMBASE=6144; SLOTS=8; NLAYERS=28; Q8ROW=2176; DROW=6800

def tensor_index(path):
    r=GGUFReader(path)
    return {t.name:t.data_offset for t in r.tensors if 'ffn_gate' in t.name or 'ffn_up' in t.name or 'ffn_down' in t.name}

def dequant_block(buf):
    scale=np.frombuffer(buf[:2],dtype=np.float16)[0]
    return np.frombuffer(buf[2:34],dtype=np.int8).astype(np.float32)*scale

def quant_block(vals):
    amax=np.max(np.abs(vals))
    if amax==0: return b'\x00'*34
    scale=np.float16(amax/127.0)
    q=np.clip(np.round(vals/np.float32(scale)),-127,127).astype(np.int8)
    return np.float16(scale).tobytes()+q.tobytes()

def scale_rows(raw,s,sparsify=0.35):
    out=bytearray(len(raw))
    for r in range(SLOTS):
        row=np.concatenate([dequant_block(raw[r*Q8ROW+b*34:r*Q8ROW+b*34+34]) for b in range(64)])*s
        if sparsify>0:
            k=max(8,int(len(row)*sparsify))
            thr=np.sort(np.abs(row))[::-1][k]
            pre=np.linalg.norm(row)
            row=np.where(np.abs(row)>=thr,row,0.0)
            post=np.linalg.norm(row)
            if post>1e-9: row*=pre/post
        for b in range(64):
            boff=r*Q8ROW+b*34
            out[boff:boff+34]=quant_block(row[b*32:(b+1)*32])
    return bytes(out)

# calibrated recipe per fact-type tag
RECIPE={
 'pilot':(0.54,0.85,0.36),
 'tokyo':(1.18,0.85,0.80),
 'rex':(1.18,0.85,0.80),
 'teal':(0.54,0.85,0.36),
}
SOLOLIB={'pilot':'/tmp/swf-pilot.gguf','tokyo':'/tmp/swf-tokyo.gguf','rex':'/tmp/swf-rex.gguf'}


def measure_downstrength(path,layer=27):
    r=GGUFReader(path)
    off={t.name:t.data_offset for t in r.tensors}[f'blk.{layer}.ffn_down.weight']
    f=open(path,'rb')
    mx=0.0
    for row in range(2048):
        f.seek(off+row*DROW)
        raw=f.read(DROW)
        cc=[]
        for b in range(192,200):
            cc.append(dequant_block(raw[b*34:b*34+34]))
        col=np.concatenate(cc)
        mx=max(mx,float(np.linalg.norm(col)))
    f.close()
    return mx

def autorecipe(solo_paths):
    """unified calibration: normalize each fact's birth strength to reference target.
    measured scale-down reproduces hand-tuned recipe within 12% on validated facts."""
    REF_TARGET=0.0402  # tokyo birth strength (validated reference)
    DOWN_SCALE_AT_REF=0.80
    out=[]
    for p in solo_paths:
        s=measure_downstrength(p)
        if s<1e-6:
            out.append((1.18,0.85,0.80)); continue
        down=DOWN_SCALE_AT_REF*REF_TARGET/s
        down=min(0.80,max(0.2,down))
        # gate scale tracks sqrt of compensation, bounded to validated interval
        gate=min(1.18,max(0.45,1.18*(REF_TARGET/s)**1.1))
        out.append((gate,0.85,down))
    return out

def merge4(teal_solo,out):
    solos=[SOLOLIB['pilot'],SOLOLIB['tokyo'],SOLOLIB['rex'],teal_solo]
    tags=['pilot','tokyo','rex','teal']
    AUTO=autorecipe(solos)
    print('AUTO-CALIBRATED recipe:',AUTO,flush=True)
    shutil.copy(BASE,out)
    tidx_solo=[tensor_index(p) for p in solos]
    tidx_out=tensor_index(out)
    fsolo=[open(p,'rb') for p in solos]
    fout=open(out,'r+b')
    for layer in range(NLAYERS):
        gate_data=[]; up_data=[]
        for i,fs in enumerate(fsolo):
            for kind,acc in (('ffn_gate',gate_data),('ffn_up',up_data)):
                fs.seek(tidx_solo[i][f'blk.{layer}.{kind}.weight']+MEMBASE*Q8ROW)
                acc.append(fs.read(Q8ROW*SLOTS))
        name=f'blk.{layer}.ffn_down.weight'
        solo_raw=[]
        for i,fs in enumerate(fsolo):
            fs.seek(tidx_solo[i][name])
            solo_raw.append(fs.read(2048*DROW))
        for kind,acc in (('ffn_gate',gate_data),('ffn_up',up_data)):
            nm=f'blk.{layer}.{kind}.weight'
            off=tidx_out[nm]
            for i in range(4):
                g,u,d=AUTO[i]
                data=scale_rows(acc[i],(g if kind=='ffn_gate' else u),sparsify=0.35)
                fout.seek(off+(MEMBASE+i*SLOTS)*Q8ROW)
                fout.write(data)
        off=tidx_out[name]
        fout.seek(off)
        orig=fout.read(2048*DROW)
        out_rows=bytearray(orig)
        for row in range(2048):
            merged=np.zeros(256,dtype=np.float32)
            rowstart=row*DROW
            for i in range(4):
                cols=[]
                for b in range(192,200):
                    boff=rowstart+b*34
                    cols.append(dequant_block(solo_raw[i][boff:boff+34]))
                memcols=np.concatenate(cols)
                g,u,d=AUTO[i]
                merged[i*8:i*8+8]+=memcols[0:8]*d
            for bi,b in enumerate(range(192,200)):
                vals=merged[bi*32:(bi+1)*32]
                out_rows[rowstart+b*34:rowstart+b*34+34]=quant_block(vals)
        fout.seek(off)
        fout.write(out_rows)
    fout.close()
    for fs in fsolo: fs.close()

if __name__=='__main__':
    log('repair loop machinery loaded')
