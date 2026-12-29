import torch,torch.nn as nn

conv1 = nn.Conv2d(in_channels=1,out_channels=1,kernel_size=3,stride=1,padding=1,bias=False)
conv2 = nn.Conv2d(in_channels=8,out_channels=16,kernel_size=3,stride=1,padding=1)
pool = nn.MaxPool2d(kernel_size=2,stride=2)

x = torch.tensor([
    [0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,1,1,0,0,0,0],
    [0,0,0,1,1,1,0,0,0,0],
    [0,0,0,1,1,1,0,0,0,0],
    [0,0,0,0,1,1,0,0,0,0],
    [0,0,0,0,1,1,0,0,0,0],
    [0,0,0,0,1,1,0,0,0,0],
    [0,0,1,1,1,1,1,1,0,0],
    [0,0,1,1,1,1,1,1,0,0],
    [0,0,0,0,0,0,0,0,0,0]
]
)

edge = torch.tensor([
    [1.,0.,-1.],
    [1.,0.,-1.],
    [1.,0.,-1.]
])

conv1.weight.data = edge.view(1,1,3,3)
conv1.weight.requires_grad_(False)
print(x)
y=conv1(x)
print(y)