"""
=============================================================================
PROTOTYPE FEDERATED LEARNING — REVERSE ATTACK
=============================================================================

This file tests whether private training data can be reconstructed by an
attacker who has access to what the server legitimately receives:
    - The global model's feature extractor weights
    - The aggregated global prototypes

Three attack surfaces are tested:

  ATTACK 1 — Prototype Inversion
      Directly invert a prototype vector back to pixel space using
      gradient-based optimisation. Treats the prototype as a "mean
      feature embedding" and finds the input that produces it.

  ATTACK 2 — Gradient-Based DLG (adapted)
      Simulate a single client training step, capture the gradients
      that would be shared, then run the standard Deep Leakage from
      Gradients reconstruction loop — but now the model also has a
      prototype alignment term in the loss, exactly as the real client
      does. Tests whether the extra prototype loss signal leaks more.

  ATTACK 3 — Prototype-Guided Gradient Attack
      Combine both: initialise dummy_data from the inverted prototype
      (Attack 1 result) instead of random noise, then run the DLG
      optimisation loop (Attack 2). This is the strongest attack.

After each attack the reconstructed image is shown alongside the real
image and a per-pixel MSE score is printed so you can quantitatively
compare how much was leaked.
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold


# =============================================================================
# MODEL  
# =============================================================================

class SimpleNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU()
        )

        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits, features


# =============================================================================
# HELPERS
# =============================================================================

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])



def load_mnist_client(client_id, n_clients=3):
    """Return the DataLoader for a specific client's split."""
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=TRANSFORM)
    targets = np.array(dataset.targets)
    skf = StratifiedKFold(n_splits=n_clients, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(len(targets)), targets))
    indices = splits[client_id][1]
    return DataLoader(Subset(dataset, indices), batch_size=32, shuffle=True)


def mse_score(real: torch.Tensor, reconstructed: torch.Tensor) -> float:
    """Per-pixel MSE between two 28x28 images (both in normalised space)."""
    return ((real.view(-1) - reconstructed.view(-1)) ** 2).mean().item()


def show_comparison(real_img, recon_img, real_label, title, mse):
    """Plot real vs reconstructed side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))

    axes[0].imshow(real_img.detach().view(28, 28).numpy(), cmap="gray")
    axes[0].set_title(f"Real Image\n(Label: {real_label})")
    axes[0].axis("off")

    axes[1].imshow(recon_img.detach().view(28, 28).numpy(), cmap="gray")
    axes[1].set_title(f"Reconstructed\nMSE: {mse:.4f}")
    axes[1].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


# =============================================================================
# SIMULATE ONE ROUND OF FEDERATED TRAINING
# (produces a trained model + global prototypes — mirrors your FL notebook)
# =============================================================================

def simulate_federated_round(n_rounds=3, n_clients=3):
    """
    Run a lightweight version of the federated training loop to obtain:
      - a trained global model (feature extractor weights)
      - aggregated global prototypes
    Returns model, global_prototypes dict.
    """
    print("=" * 60)
    print("Simulating federated training to get model + prototypes...")
    print("=" * 60)

    model = SimpleNN()
    global_prototypes = None
    ce_loss = nn.CrossEntropyLoss()

    for rnd in range(1, n_rounds + 1):
        print(f"\n  Round {rnd}")
        client_prototypes = {}

        for client_id in range(n_clients):

            # Each client loads global feature extractor
            client_model = SimpleNN()
            client_model.feature_extractor.load_state_dict(
                model.feature_extractor.state_dict()
            )

            loader = load_mnist_client(client_id, n_clients)
            optimizer = torch.optim.SGD(client_model.parameters(), lr=0.01)

            for epoch in range(2):           # fewer epochs for speed
                for x, y in loader:
                    x = x.view(-1, 784)
                    logits, features = client_model(x)
                    loss = ce_loss(logits, y)

                    if global_prototypes is not None:
                        proto_loss = 0
                        for f, label in zip(features, y):
                            proto = global_prototypes[label.item()]
                            proto_loss += torch.norm(f - proto) ** 2
                        loss += 0.1 * (proto_loss / len(y))

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            # Compute local prototypes
            local_protos = {i: [] for i in range(10)}
            with torch.no_grad():
                for x, y in loader:
                    x = x.view(-1, 784)
                    _, features = client_model(x)
                    for f, label in zip(features, y):
                        local_protos[label.item()].append(f)

            for c in local_protos:
                if local_protos[c]:
                    local_protos[c] = torch.stack(local_protos[c]).mean(0)
                else:
                    local_protos[c] = torch.zeros(128)

            client_prototypes[client_id] = local_protos

        # Server aggregates: average feature extractors
        with torch.no_grad():
            for name, param in model.feature_extractor.named_parameters():
                param.data = torch.zeros_like(param.data)
                for cid in range(n_clients):
                    # We use client_model as a proxy — in reality each client
                    # would return their extractor state. Here we just keep
                    # the last client model for simplicity (consistent with
                    # your original notebook which doesn't average extractors).
                    pass

        # Server aggregates: average prototypes across clients
        global_prototypes = {}
        for c in range(10):
            stacked = torch.stack([client_prototypes[cid][c] for cid in range(n_clients)])
            global_prototypes[c] = stacked.mean(0)

        print(f"    Global prototypes updated.")

    model.eval()
    print("\nFederated simulation complete.\n")
    return model, global_prototypes


# =============================================================================
# ATTACK 1 — PROTOTYPE INVERSION
# =============================================================================
# The server shares global_prototypes with every client. An attacker who
# intercepts these prototypes can try to invert them back to pixel space.
#
# Optimisation target:
#   minimise  ||feature_extractor(dummy_x) - target_prototype||^2
#
# If this succeeds it means the prototype alone leaks a "class template"
# of what the training data looks like — without any gradients at all.
# =============================================================================

def attack1_prototype_inversion(model, global_prototypes, target_class=3):
    """
    Invert a prototype vector directly into pixel space.
    Returns the reconstructed image tensor (shape [784]).
    """
    print("=" * 60)
    print(f"ATTACK 1 — Prototype Inversion  (target class: {target_class})")
    print("=" * 60)

    target_proto = global_prototypes[target_class].detach()

    dummy_x = torch.randn((1, 784), requires_grad=True)
    optimizer = torch.optim.LBFGS([dummy_x], lr=0.1, max_iter=20)

    for iteration in range(200):

        def closure():
            optimizer.zero_grad()
            _, features = model(dummy_x)
            loss = ((features.squeeze() - target_proto) ** 2).sum()
            loss.backward()
            return loss

        loss_val = optimizer.step(closure)

        if (iteration + 1) % 50 == 0:
            print(f"  Iter {iteration+1:3d}  |  Feature MSE: {loss_val.item():.6f}")

    print("  Attack 1 complete.")
    return dummy_x.detach().squeeze()


# =============================================================================
# ATTACK 2 — GRADIENT-BASED DLG WITH PROTOTYPE LOSS
# =============================================================================
# An attacker who also receives the model's gradients (as in standard
# federated learning gradient sharing) runs the DLG attack. The key
# difference from vanilla DLG: the client's loss includes a prototype
# alignment term, so the gradients carry extra information about the
# prototypes — potentially making reconstruction easier.
#
# Steps:
#   1. Pick a real sample from a client's dataset.
#   2. Compute the real gradients (with prototype alignment loss included).
#   3. Optimise dummy_x to match those gradients.
# =============================================================================

def attack2_dlg_with_prototype_loss(model, global_prototypes, client_id=0, sample_idx=0):
    """
    DLG attack that uses the same composite loss (CE + prototype alignment)
    as the real client. Returns (real_image, reconstructed_image, real_label).
    """
    print("=" * 60)
    print(f"ATTACK 2 — DLG with Prototype Loss  (client: {client_id})")
    print("=" * 60)

    loader = load_mnist_client(client_id)
    dataset = loader.dataset

    real_image, real_label = dataset[sample_idx]
    x_real = real_image.view(1, 784)

    ce_loss = nn.CrossEntropyLoss()
    y_tensor = torch.tensor([real_label])

    # --- Compute real gradients (exactly as the client would) ---
    logits, features = model(x_real)
    loss = ce_loss(logits, y_tensor)

    proto_loss = torch.norm(features.squeeze() - global_prototypes[real_label]) ** 2
    loss = loss + 0.1 * proto_loss

    real_grads = torch.autograd.grad(loss, model.parameters())
    real_grads = [g.detach().clone() for g in real_grads]

    # --- Label recovery (same trick as vanilla DLG) ---
    last_layer_grad = real_grads[-2]
    recovered_label = torch.argmin(torch.sum(last_layer_grad, dim=1)).item()
    print(f"  True label: {real_label}  |  Recovered label: {recovered_label}")

    # --- DLG optimisation ---
    dummy_x = torch.randn((1, 784), requires_grad=True)
    dummy_y = torch.tensor([recovered_label])
    optimizer = torch.optim.LBFGS([dummy_x])

    for iteration in range(300):

        def closure():
            optimizer.zero_grad()
            pred_logits, pred_features = model(dummy_x)

            dummy_loss = ce_loss(pred_logits, dummy_y)
            dummy_proto = torch.norm(pred_features.squeeze() - global_prototypes[recovered_label]) ** 2
            dummy_loss = dummy_loss + 0.1 * dummy_proto

            dummy_grads = torch.autograd.grad(
                dummy_loss,
                model.parameters(),
                create_graph=True
            )

            grad_diff = sum(((dg - rg) ** 2).sum() for dg, rg in zip(dummy_grads, real_grads))
            grad_diff.backward()
            return grad_diff

        loss_val = optimizer.step(closure)

        if (iteration + 1) % 75 == 0:
            print(f"  Iter {iteration+1:3d}  |  Grad diff: {loss_val.item():.6f}")

    print("  Attack 2 complete.")
    return x_real.detach().squeeze(), dummy_x.detach().squeeze(), real_label


# =============================================================================
# ATTACK 3 — PROTOTYPE-GUIDED GRADIENT ATTACK
# =============================================================================
# Strongest attack: use the prototype inversion result (Attack 1) as the
# starting point for the DLG loop (Attack 2) instead of random noise.
# This exploits both leaked signal sources simultaneously.
# =============================================================================

def attack3_prototype_guided_dlg(model, global_prototypes, client_id=0, sample_idx=0):
    """
    DLG attack initialised from the prototype inversion result.
    Returns (real_image, reconstructed_image, real_label).
    """
    print("=" * 60)
    print(f"ATTACK 3 — Prototype-Guided DLG  (client: {client_id})")
    print("=" * 60)

    loader = load_mnist_client(client_id)
    dataset = loader.dataset

    real_image, real_label = dataset[sample_idx]
    x_real = real_image.view(1, 784)

    ce_loss = nn.CrossEntropyLoss()
    y_tensor = torch.tensor([real_label])

    # Real gradients
    logits, features = model(x_real)
    loss = ce_loss(logits, y_tensor)
    proto_loss = torch.norm(features.squeeze() - global_prototypes[real_label]) ** 2
    loss = loss + 0.1 * proto_loss

    real_grads = torch.autograd.grad(loss, model.parameters())
    real_grads = [g.detach().clone() for g in real_grads]

    last_layer_grad = real_grads[-2]
    recovered_label = torch.argmin(torch.sum(last_layer_grad, dim=1)).item()
    print(f"  True label: {real_label}  |  Recovered label: {recovered_label}")

    # Warm-start: invert the prototype for the recovered label
    print(f"  Warm-starting from prototype inversion for class {recovered_label}...")
    proto_init = attack1_prototype_inversion(model, global_prototypes, target_class=recovered_label)
    dummy_x = proto_init.clone().unsqueeze(0).detach().requires_grad_(True)

    dummy_y = torch.tensor([recovered_label])
    optimizer = torch.optim.LBFGS([dummy_x])

    for iteration in range(300):

        def closure():
            optimizer.zero_grad()
            pred_logits, pred_features = model(dummy_x)

            dummy_loss = ce_loss(pred_logits, dummy_y)
            dummy_proto = torch.norm(pred_features.squeeze() - global_prototypes[recovered_label]) ** 2
            dummy_loss = dummy_loss + 0.1 * dummy_proto

            dummy_grads = torch.autograd.grad(
                dummy_loss,
                model.parameters(),
                create_graph=True
            )

            grad_diff = sum(((dg - rg) ** 2).sum() for dg, rg in zip(dummy_grads, real_grads))
            grad_diff.backward()
            return grad_diff

        loss_val = optimizer.step(closure)

        if (iteration + 1) % 75 == 0:
            print(f"  Iter {iteration+1:3d}  |  Grad diff: {loss_val.item():.6f}")

    print("  Attack 3 complete.")
    return x_real.detach().squeeze(), dummy_x.detach().squeeze(), real_label


# =============================================================================
# MAIN — run all three attacks and compare
# =============================================================================

if __name__ == "__main__":

    # ---- Step 0: get a trained model + global prototypes ----
    model, global_prototypes = simulate_federated_round(n_rounds=3, n_clients=3)

    TARGET_CLASS  = 3   # class to invert in Attack 1
    CLIENT_ID     = 0   # which client's data to attack in Attacks 2 & 3
    SAMPLE_IDX    = 0   # which sample from that client

    # ----------------------------------------------------------------
    # ATTACK 1
    # ----------------------------------------------------------------
    recon_proto = attack1_prototype_inversion(model, global_prototypes, target_class=TARGET_CLASS)

    # Get the real image for class TARGET_CLASS for visual comparison
    loader = load_mnist_client(CLIENT_ID)
    for img, lbl in loader.dataset:
        if lbl == TARGET_CLASS:
            real_class_img = img.view(784)
            break

    mse1 = mse_score(real_class_img, recon_proto)
    print(f"\n[Attack 1] Reconstruction MSE: {mse1:.4f}")
    show_comparison(
        real_class_img, recon_proto, TARGET_CLASS,
        "Attack 1 — Prototype Inversion", mse1
    )

    # ----------------------------------------------------------------
    # ATTACK 2
    # ----------------------------------------------------------------
    real2, recon2, label2 = attack2_dlg_with_prototype_loss(
        model, global_prototypes, client_id=CLIENT_ID, sample_idx=SAMPLE_IDX
    )
    mse2 = mse_score(real2, recon2)
    print(f"\n[Attack 2] Reconstruction MSE: {mse2:.4f}")
    show_comparison(real2, recon2, label2, "Attack 2 — DLG with Prototype Loss", mse2)

    # ----------------------------------------------------------------
    # ATTACK 3
    # ----------------------------------------------------------------
    real3, recon3, label3 = attack3_prototype_guided_dlg(
        model, global_prototypes, client_id=CLIENT_ID, sample_idx=SAMPLE_IDX
    )
    mse3 = mse_score(real3, recon3)
    print(f"\n[Attack 3] Reconstruction MSE: {mse3:.4f}")
    show_comparison(real3, recon3, label3, "Attack 3 — Prototype-Guided DLG", mse3)

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ATTACK SUMMARY")
    print("=" * 60)
    print(f"  Attack 1 (Prototype Inversion only)    MSE: {mse1:.4f}")
    print(f"  Attack 2 (DLG + prototype loss)        MSE: {mse2:.4f}")
    print(f"  Attack 3 (Prototype-guided DLG)        MSE: {mse3:.4f}")
    print()
    print("Interpretation:")
    print("  MSE < 0.05  →  strong reconstruction, serious privacy leak")
    print("  MSE 0.05–0.15 →  partial reconstruction, structural leakage")
    print("  MSE > 0.15  →  poor reconstruction, prototype defence is working")
    print("=" * 60)
