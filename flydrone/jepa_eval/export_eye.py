import flyvis
import torch as t

t.set_num_threads(1)
t.set_grad_enabled(False)
view = flyvis.NetworkView("flow/0000/000")
net = view.init_network()
dec = view.init_decoder()["flow"].eval()
import numpy as np

net.clamp()
params = net._param_api()
index = net.stimulus.input_index
print(
    "shape",
    params.nodes.bias.shape,
    params.nodes.time_const.shape,
    params.edges.weight.shape,
)
u = net.connectome.nodes.u[:][index[0]]
v = net.connectome.nodes.v[:][index[0]]
print("uv", u[:8], v[:8])
W = params.edges.weight.cpu().numpy()
np.savez(
    "graph.npz",
    src=net._source_indices.numpy(),
    dst=net._target_indices.numpy(),
    w=W,
    b=params.nodes.bias.numpy(),
    tau=params.nodes.time_const.numpy(),
    index=index,
    u=u,
    v=v,
)
rng = np.random.default_rng(10)
movie = rng.random((16, 721), dtype=np.float32)
inp = np.zeros((1, 16, net.n_nodes), np.float32)
for j in range(16):
    inp[0, j, index] = movie[j]
y = net(t.from_numpy(inp), dt=0.02)
pred = dec(y)
print("output", y.shape, pred.shape)
np.savez("ref.npz", movie=movie, s=y[0].numpy(), flow=pred[0].numpy())
d = t.jit.trace(dec, y[:, :1], check_trace=False)
d.save("decode.pt")
print("error", (d(y[:, -1:]) - pred[:, -1:]).abs().max())
