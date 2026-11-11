import sys, struct, numpy as np, torch
sys.path.insert(0,'trainer')
from glm_torch import Layer
def load(path):
    with open(path,'rb') as f:
        _, n, d, l = struct.unpack("4sIII", f.read(16)); sz=n*d
        rd = lambda c: np.fromfile(f, dtype=np.float32, count=c)
        a=rd(sz).reshape(n,d); _=rd(sz); ffn=rd(sz).reshape(n,d); lo=rd(sz).reshape(n,d)
    return n,a,ffn,lo
n,_,_,x_in = load("results/stage0/ref/ref_layer15.bin")
_,mid_ref,ffn_ref,out_ref = load("results/stage0/ref/ref_layer16.bin")
x = torch.tensor(x_in).to("mps", torch.bfloat16); pos = torch.arange(n, device="mps")
L = Layer(16)
def m(a,b):
    a=torch.tensor(a).flatten(); b=b.float().cpu().flatten()
    return round(torch.nn.functional.cosine_similarity(a,b,dim=0).item(),5), round(((a-b).norm()/a.norm()).item(),4)
with torch.no_grad():
    for rs in ("neox","normal"):
        for g in ("sigmoid","softmax"):
            mid,out = L.forward(x,pos,rs,g,return_mid=True)
            print(f"rope={rs:6s} gate={g:7s} attn_resid(cos,relerr)={m(mid_ref,mid)} l_out={m(out_ref,out)}")
