import torch
from src.models import LeNetCNN, MobileLiteCNN, count_parameters
x = torch.zeros(2,1,250,90)
m = LeNetCNN(); print('lenet params', count_parameters(m))
h = x
names = ['conv1','pool1','conv2','pool2','conv3','pool3']
mods = list(m.encoder)
for n, mod in zip(names, mods):
    h = mod(h); print(n, tuple(h.shape))
print('lenet out', tuple(m(x).shape))
m2 = MobileLiteCNN(); print('mobile params', count_parameters(m2))
h = x
mods2 = list(m2.encoder)
for i, mod in enumerate(mods2):
    h = mod(h); print('m', i, type(mod).__name__, tuple(h.shape))
print('m pool', tuple(m2.pool(h).shape))
