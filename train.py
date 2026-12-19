"""Train tiny GPT on Tok docs text (numpy, manual backprop, Adam)."""
import numpy as np, os, sys, time, collections
from model import CFG, init_params, forward, backward, export, generate, load as load_weights

def corpus():
    from corpus import build
    text,stats=build(); print('corpus by language',stats)
    return text

def main():
    # usage: train.py [steps] [--init weights.bin] [--extra file --tag text] [--out weights.bin]
    args=sys.argv[1:]; steps=1500; init=None; extra=None; tag='text'; out='weights.bin'
    i=0
    while i<len(args):
        if args[i]=='--init': init=args[i+1]; i+=2
        elif args[i]=='--extra': extra=args[i+1]; i+=2
        elif args[i]=='--tag': tag=args[i+1]; i+=2
        elif args[i]=='--out': out=args[i+1]; i+=2
        else: steps=int(args[i]); i+=1
    text=corpus()
    if extra:
        feed=open(extra,encoding='utf-8',errors='ignore').read()
        feed=''.join(c if (32<=ord(c)<127 or c in '\n\t') else ' ' for c in feed).replace('\t','  ')
        # mix: repeat fed text to ~25% of corpus to limit catastrophic forgetting
        reps=max(1,int(len(text)*0.33/max(len(feed),1)))
        text=text+(f'<{tag}>\n'+feed+'\n')*reps
        print(f'fed {extra}: {len(feed)} chars x{reps} as <{tag}>')
    if init:
        _p,_c,vocab=load_weights(init)
    else:
        freq=collections.Counter(text)
        vocab=[ord(c) for c,_ in freq.most_common(80)]
        if 32 not in vocab: vocab[-1]=32
        vocab=sorted(set(vocab))
    stoi={c:i for i,c in enumerate(vocab)}
    data=np.array([stoi.get(ord(c),stoi[32]) for c in text],dtype=np.int64)
    cfg=dict(CFG,vocab=len(vocab)); print('corpus chars',len(text),'vocab',len(vocab),cfg)
    rng=np.random.default_rng(42); p=init_params(cfg,rng)
    if init:
        p0,cfg0,vocab0=load_weights(init)
        assert cfg0==cfg and vocab0==vocab, 'init checkpoint config/vocab mismatch'
        p=p0; print('fine-tuning from',init)
    print('params',sum(v.size for v in p.values()))
    # gradient check on tiny slice
    idx=data[:8].reshape(1,8); tgt=data[1:9].reshape(1,8)
    loss,cache=forward(p,cfg,idx,tgt); g=backward(p,cfg,idx,tgt,cache)
    k='l0.wqkv'; i,j=3,5; eps=1e-6; old=p[k][i,j]
    p[k][i,j]=old+eps; lp,_=forward(p,cfg,idx,tgt)
    p[k][i,j]=old-eps; lm,_=forward(p,cfg,idx,tgt); p[k][i,j]=old
    print(f'gradcheck analytic {g[k][i,j]:.6f} numeric {(lp-lm)/(2*eps):.6f}')
    m={k:np.zeros_like(v) for k,v in p.items()}; v={k:np.zeros_like(x) for k,x in p.items()}
    B,T=32,cfg['ctx']; t0=time.time()
    for step in range(1,steps+1):
        starts=rng.integers(0,len(data)-T-1,B)
        idx=np.stack([data[s:s+T] for s in starts]); tgt=np.stack([data[s+1:s+T+1] for s in starts])
        loss,cache=forward(p,cfg,idx,tgt); g=backward(p,cfg,idx,tgt,cache)
        lr=float(os.environ.get('LR','3e-3'))*(0.5*(1+np.cos(np.pi*step/steps)))+1e-4
        for k in p:
            gg=np.clip(g[k],-1,1)
            m[k]=0.9*m[k]+0.1*gg; v[k]=0.999*v[k]+0.001*gg*gg
            mh=m[k]/(1-0.9**step); vh=v[k]/(1-0.999**step)
            p[k]-=lr*mh/(np.sqrt(vh)+1e-8)
        if step%100==0 or step==1:
            print(f'step {step} loss {loss:.3f} {time.time()-t0:.0f}s',flush=True)
    export(p,cfg,vocab,out)
    print(out,os.path.getsize(out),'bytes')
    print('--- sample (python ref, temp 0.8) ---')
    for tag in ['<tok>\nfn ','<python>\ndef ','<js>\nfunction ','<rust>\nfn ','<c>\n#include','<asm>\n','<sql>\nSELECT ']:
        print('---',tag.strip(),'---'); print(generate(p,cfg,vocab,tag,120,0.8,10,7))

if __name__=='__main__': main()
