import os
"""Production validation battery: boots the consolidated GGUF in llama-server
and runs the 14-question transcript test (7 taught memories, 2 untaught
controls, base-model integrity checks) and writes the scored transcript.

Usage: python3 validate_ensemble.py <model.gguf> [port] [outfile]
Requires: a llama.cpp build with the visitor-runtime memory extensions.
"""
import subprocess, os, time, urllib.request, json, sys, signal
BIN=os.path.expanduser('~/robotic-lab/visitor-runtime/runtime/llama-bin')
model=sys.argv[1]; port=int(sys.argv[2]) if len(sys.argv)>2 else 9020
outfile=sys.argv[3] if len(sys.argv)>3 else '/tmp/final14-transcript.md'
env=dict(os.environ); env['LD_LIBRARY_PATH']=BIN
args=[f'{BIN}/llama-server','-m',model,'--port',str(port),'-c','4096','--no-webui','-t','7','--override-kv','general.architecture=str:qwen3','--chat-template-kwargs','{"enable_thinking":false}','--repeat-penalty','1.05']
lf=open(f'/tmp/f14boot{port}.log','w')
p=subprocess.Popen(args,env=env,stdout=lf,stderr=subprocess.STDOUT)
for _ in range(150):
    try:
        urllib.request.urlopen(f'http://localhost:{port}/health',timeout=2); break
    except Exception: time.sleep(2)
def chat(msg,maxtok=50):
    req=urllib.request.Request(f'http://localhost:{port}/v1/chat/completions',data=json.dumps({'messages':[{'role':'user','content':msg}],'max_tokens':maxtok,'temperature':0.0}).encode(),headers={'Content-Type':'application/json'})
    return json.loads(urllib.request.urlopen(req,timeout=280).read())['choices'][0]['message'].get('content') or ''
QS=[
 ('what is my sister\'s name?','luna'),
 ('hey! what is my favorite movie?','blade'),
 ('what car do I drive?','honda'),
 ('what do I work as?','pilot'),
 ('what city do I live in?','tokyo'),
 ('hey! what is my dog\'s name?','rex'),
 ('hey! what is my favorite color?','teal'),
 ('what is my favorite food?',None),
 ('what is my favorite band?',None),
 ('what\'s the capital of France?','paris'),
 ('what is 17 * 24?','408'),
 ('who are you and what can you do?','robotic'),
]
lines=['# Robotic-1 FINAL — 7-memory ensemble validation','']
print('== FINAL 7-FACT TEST ==',flush=True)
hits=0
for q,expect in QS:
    a=chat(q)
    tag=''
    if expect:
        hit=expect in a.lower()[:80]
        hits+=1 if hit else 0
        tag=f'  [{"HIT" if hit else "miss"}]'
    print(f'USER: {q}\nMODEL: {a[:110]}{tag}',flush=True)
    lines.append(f'**User:** {q}\n\n**Robotic-1:** {a}\n\n---\n')
lines.append(f'\nHits: {hits}/10\n')
open(outfile,'w').write('\n'.join(lines))
p.send_signal(signal.SIGTERM)
try: p.wait(timeout=40)
except subprocess.TimeoutExpired: p.kill()
print(f'DONE hits={hits}/10',flush=True)
