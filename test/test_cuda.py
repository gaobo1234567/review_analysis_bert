import torch
print(torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'no gpu')
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
x = torch.randn(3, 3).cuda()
y = torch.randn(3, 3).cuda()
z = x @ y

print(z)
print(z.device)