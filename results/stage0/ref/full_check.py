import sys, ast, math, time, torch
sys.path.insert(0,'trainer')
from glm_torch import Layer, rms
toks = ast.literal_eval(open("results/stage0/ref/test_tokens.txt").read().strip())
print("n tokens", len(toks), toks[:3])
N = 2048
ids = torch.tensor(toks[:N], device="mps")
head = torch.load("results/stage0/fp16cache/head.pt", map_location="cpu", mmap=True)
dt = torch.bfloat16
x = head["tok_embd"][ids.cpu()].to("mps", dt)
pos = torch.arange(N, device="mps")
t0 = time.time()
with torch.no_grad():
    for i in range(47):
        L = Layer(i); x = L.forward(x, pos); L.free()
    xn = rms(x, head["output_norm"].to("mps"))
    logits = (xn @ head["output"].to("mps", dt).T).float()
first = N // 2
lp = torch.log_softmax(logits[first-1:N-1], -1)            # positions first..N-1 predicted from previous
nll = -lp.gather(-1, ids[first:N, None]).squeeze(-1)
print(f"torch PPL chunk1 = {math.exp(nll.mean().item()):.4f}  (llama.cpp vanilla chunk1 = 5.3283)  time {time.time()-t0:.1f}s")
