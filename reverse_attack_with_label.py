import torch
import torch.nn as nn

class SimpleNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(784,128),
            nn.ReLU(),
            nn.Linear(128,10)
        )

    def forward(self,x):
        return self.net(x)
    
from torchvision import datasets, transforms

transform = transforms.ToTensor()

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

image,label = dataset[0]

model = SimpleNN()

loss_fn = nn.CrossEntropyLoss()

x = image.view(1,-1)

output = model(x)

loss = loss_fn(output, torch.tensor([label]))

grads = torch.autograd.grad(loss, model.parameters())

original_grads = [g.detach().clone() for g in grads]


last_layer_grad = original_grads[-2]

recovered_label = torch.argmin(torch.sum(last_layer_grad, dim=1)).item()

print("Recovered label:", recovered_label)


dummy_data = torch.randn((1,784), requires_grad=True)

dummy_label = torch.tensor([recovered_label])

optimizer = torch.optim.LBFGS([dummy_data])

for iteration in range(300):

    def closure():

        optimizer.zero_grad()

        pred = model(dummy_data)

        loss = loss_fn(pred, dummy_label)

        dummy_grads = torch.autograd.grad(
            loss,
            model.parameters(),
            create_graph=True
        )

        grad_diff = 0

        for gx, gy in zip(dummy_grads, original_grads):
            grad_diff += ((gx - gy)**2).sum()

        grad_diff.backward()

        return grad_diff

    optimizer.step(closure)


    import matplotlib.pyplot as plt

reconstructed = dummy_data.detach().view(28,28)

import matplotlib.pyplot as plt

# Real image
real_img = image.view(28,28)

# Reconstructed image
reconstructed_img = dummy_data.detach().view(28,28)

plt.figure(figsize=(8,4))

# Real image
plt.subplot(1,2,1)
plt.imshow(real_img, cmap="gray")
plt.title(f"Real Image (Label: {label})")
plt.axis("off")

# Reconstructed image
plt.subplot(1,2,2)
plt.imshow(reconstructed_img, cmap="gray")
plt.title("Reconstructed Image")
plt.axis("off")

plt.show()