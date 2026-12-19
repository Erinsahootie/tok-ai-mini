"""Tiny char-level GPT: numpy training (manual backprop) + reference forward.
Inference headline is tok_ai_mini.tok; this file trains and exports weights.bin.
Architecture: pre-LN transformer, multi-head causal attention, ReLU MLP.
"""
import numpy as np, struct, json, os

CFG = dict(vocab=0, d=64, layers=2, heads=4, ctx=64, mlp=256)

def init_params(cfg, rng):
    V,d,L,H,M = cfg['vocab'],cfg['d'],cfg['layers'],cfg['heads'],cfg['mlp']
    s = lambda *sh: (rng.standard_normal(sh)*0.02).astype(np.float64)
    p = {'tok_emb':s(V,d), 'pos_emb':s(cfg['ctx'],d),
         'lnf_g':np.ones(d), 'lnf_b':np.zeros(d), 'head':s(d,V), 'head_b':np.zeros(V)}
    for i in range(L):
        p[f'l{i}.ln1_g']=np.ones(d); p[f'l{i}.ln1_b']=np.zeros(d)
        p[f'l{i}.wqkv']=s(d,3*d); p[f'l{i}.bqkv']=np.zeros(3*d)
        p[f'l{i}.wo']=s(d,d); p[f'l{i}.bo']=np.zeros(d)
        p[f'l{i}.ln2_g']=np.ones(d); p[f'l{i}.ln2_b']=np.zeros(d)
        p[f'l{i}.w1']=s(d,M); p[f'l{i}.b1']=np.zeros(M)
        p[f'l{i}.w2']=s(M,d); p[f'l{i}.b2']=np.zeros(d)
    return p

def ln_fwd(x,g,b):
    mu=x.mean(-1,keepdims=True); xc=x-mu
    var=(xc*xc).mean(-1,keepdims=True); inv=1.0/np.sqrt(var+1e-5)
    xh=xc*inv; return xh*g+b, (xh,inv,g)
def ln_bwd(dy,cache):
    xh,inv,g = cache; d=xh.shape[-1]
    dg=(dy*xh).sum(axis=tuple(range(dy.ndim-1))); db=dy.sum(axis=tuple(range(dy.ndim-1)))
    dxh=dy*g
    dx = inv/d*(d*dxh - dxh.sum(-1,keepdims=True) - xh*(dxh*xh).sum(-1,keepdims=True))
    return dx,dg,db

def forward(p,cfg,idx,targets=None):
    """idx (B,T) -> logits (B,T,V), cache; loss if targets given."""
    B,T=idx.shape; d,H=cfg['d'],cfg['heads']; hd=d//H
    x=p['tok_emb'][idx]+p['pos_emb'][:T]
    caches=[]
    mask=np.triu(np.ones((T,T),bool),1)
    for i in range(cfg['layers']):
        q=f'l{i}.'
        h,c1=ln_fwd(x,p[q+'ln1_g'],p[q+'ln1_b'])
        qkv=h@p[q+'wqkv']+p[q+'bqkv']
        Q,K,Vv=[a.reshape(B,T,H,hd).transpose(0,2,1,3) for a in np.split(qkv,3,axis=-1)]
        att=(Q@K.transpose(0,1,3,2))/np.sqrt(hd)
        att=np.where(mask,-1e30,att)
        att=att-att.max(-1,keepdims=True); e=np.exp(att); pr=e/e.sum(-1,keepdims=True)
        ao=(pr@Vv).transpose(0,2,1,3).reshape(B,T,d)
        x=x+ao@p[q+'wo']+p[q+'bo']
        h2,c2=ln_fwd(x,p[q+'ln2_g'],p[q+'ln2_b'])
        pre=h2@p[q+'w1']+p[q+'b1']; act=np.maximum(pre,0)
        x=x+act@p[q+'w2']+p[q+'b2']
        caches.append((c1,h,Q,K,Vv,pr,ao,c2,h2,pre,act))
    xf,cf=ln_fwd(x,p['lnf_g'],p['lnf_b'])
    logits=xf@p['head']+p['head_b']
    if targets is None: return logits,(caches,cf,xf)
    z=logits-logits.max(-1,keepdims=True); e=np.exp(z); pr=e/e.sum(-1,keepdims=True)
    loss=-np.log(pr[np.arange(B)[:,None],np.arange(T)[None,:],targets]+1e-12).mean()
    return loss,(caches,cf,xf,pr)

def backward(p,cfg,idx,targets,cache):
    caches,cf,xf,pr=cache; B,T=idx.shape; d,H=cfg['d'],cfg['heads']; hd=d//H
    g={k:np.zeros_like(v) for k,v in p.items()}
    dl=pr.copy(); dl[np.arange(B)[:,None],np.arange(T)[None,:],targets]-=1; dl/=(B*T)
    g['head']=xf.reshape(-1,d).T@dl.reshape(-1,cfg['vocab']); g['head_b']=dl.sum(axis=(0,1))
    dxf=dl@p['head'].T
    dx,g['lnf_g'],g['lnf_b']=ln_bwd(dxf,cf)
    for i in reversed(range(cfg['layers'])):
        q=f'l{i}.'; c1,h,Q,K,Vv,prA,ao,c2,h2,pre,act=caches[i]
        # mlp branch
        g[q+'w2']=act.reshape(-1,cfg['mlp']).T@dx.reshape(-1,d); g[q+'b2']=dx.sum(axis=(0,1))
        dact=dx@p[q+'w2'].T; dpre=dact*(pre>0)
        g[q+'w1']=h2.reshape(-1,d).T@dpre.reshape(-1,cfg['mlp']); g[q+'b1']=dpre.sum(axis=(0,1))
        dh2=dpre@p[q+'w1'].T
        dxn,dg,db=ln_bwd(dh2,c2); g[q+'ln2_g'],g[q+'ln2_b']=dg,db; dx=dx+dxn
        # attention branch
        g[q+'wo']=ao.reshape(-1,d).T@dx.reshape(-1,d); g[q+'bo']=dx.sum(axis=(0,1))
        dao=(dx@p[q+'wo'].T).reshape(B,T,H,hd).transpose(0,2,1,3)
        dpr=dao@Vv.transpose(0,1,3,2); dV=prA.transpose(0,1,3,2)@dao
        datt=prA*(dpr-(dpr*prA).sum(-1,keepdims=True))/np.sqrt(hd)
        dQ=datt@K; dK=datt.transpose(0,1,3,2)@Q
        dqkv=np.concatenate([a.transpose(0,2,1,3).reshape(B,T,d) for a in (dQ,dK,dV)],axis=-1)
        g[q+'wqkv']=h.reshape(-1,d).T@dqkv.reshape(-1,3*d); g[q+'bqkv']=dqkv.sum(axis=(0,1))
        dh=dqkv@p[q+'wqkv'].T
        dxn,dg,db=ln_bwd(dh,c1); g[q+'ln1_g'],g[q+'ln1_b']=dg,db; dx=dx+dxn
    np.add.at(g['tok_emb'],idx,dx); g['pos_emb'][:T]+=dx.sum(axis=0)
    return g

ORDER=['tok_emb','pos_emb']
def order(cfg):
    o=list(ORDER)
    for i in range(cfg['layers']):
        o+=[f'l{i}.{s}' for s in ('ln1_g','ln1_b','wqkv','bqkv','wo','bo','ln2_g','ln2_b','w1','b1','w2','b2')]
    return o+['lnf_g','lnf_b','head','head_b']

def export(p,cfg,vocab,path):
    with open(path,'wb') as f:
        f.write(b'TOKGPT01')
        f.write(struct.pack('<6i',cfg['vocab'],cfg['d'],cfg['layers'],cfg['heads'],cfg['ctx'],cfg['mlp']))
        f.write(bytes(vocab))
        for k in order(cfg): f.write(p[k].astype('<f4').tobytes())

def load(path):
    raw=open(path,'rb').read(); assert raw[:8]==b'TOKGPT01'
    vals=struct.unpack('<6i',raw[8:32])
    cfg=dict(zip(('vocab','d','layers','heads','ctx','mlp'),vals))
    vocab=list(raw[32:32+cfg['vocab']]); off=32+cfg['vocab']; p={}
    rng=np.random.default_rng(0); shapes={k:v.shape for k,v in init_params(cfg,rng).items()}
    for k in order(cfg):
        n=int(np.prod(shapes[k])); p[k]=np.frombuffer(raw,'<f4',n,off).reshape(shapes[k]).astype(np.float64); off+=4*n
    return p,cfg,vocab

def generate(p,cfg,vocab,prompt,n=120,temp=0.8,topk=10,seed=1):
    rng=np.random.default_rng(seed); stoi={c:i for i,c in enumerate(vocab)}
    ids=[stoi.get(ord(c),stoi[32]) for c in prompt]
    for _ in range(n):
        ctx=np.array([ids[-cfg['ctx']:]])
        logits,_=forward(p,cfg,ctx); z=logits[0,-1]/max(temp,1e-6)
        if topk>0:
            kth=np.sort(z)[-topk]; z=np.where(z<kth,-1e30,z)
        z=z-z.max(); e=np.exp(z); pr=e/e.sum()
        ids.append(int(rng.choice(len(pr),p=pr)))
    return ''.join(chr(vocab[i]) for i in ids)
