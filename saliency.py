import torch

def saliency_map(model, image_tensor, target_class):
    image_tensor.requires_grad_()

    output = model(image_tensor)
    score = output[:, target_class].sum()

    score.backward()

    saliency = image_tensor.grad.abs()
    saliency, _ = torch.max(saliency, dim=1)

    saliency = saliency - saliency.min()
    saliency = saliency / (saliency.max() + 1e-8)

    return saliency.detach().cpu().numpy()[0]
