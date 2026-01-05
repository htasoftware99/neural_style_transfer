import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_image(image_path, max_size=400, shape=None):
    """
    image_path: file path of the image to be loaded
    max_size: maximum size of the image; large images are resized to 400 px for speed
    shape: (H, W) tuple to match the style image size
    """

    image = Image.open(image_path).convert("RGB")

    # resizing
    if shape is not None:
        size = shape  # style and content have the same H x W
    else:
        size = max(image.size)  # take the longer edge
        if size > max_size:  # resize if too large
            size = max_size
        
    # transformations
    in_transform = transforms.Compose([
        transforms.Resize((size, size) if isinstance(size, int) else size),  # resize
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # mean for each channel
            std=[0.229, 0.224, 0.225]    # standard deviation for each channel
        )
    ])

    image = in_transform(image)[:3, :, :].unsqueeze(0)  # (3, H, W) -> (1, 3, H, W)
    return image.to(device)

# display image properly
def im_convert(tensor):
    """
    Converts tensor back to 0-1 range and (H, W, 3) format
    because we will visualize it with matplotlib
    """
    image = tensor.clone().detach().cpu().squeeze(0)
    # reverse normalization: multiply by std and add mean
    image = image * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    image = image.clamp(0, 1)  # clamp values to [0, 1]
    return image.permute(1, 2, 0).numpy()  # (3, H, W) -> (H, W, 3)

# gram matrix – style similarity metric
def gram_matrix(tensor):
    """
    (C, H, W) -> (C, H*W) = A, A x A.T = gram matrix
    """
    _, d, h, w = tensor.size()
    tensor = tensor.view(d, h * w)
    return torch.mm(tensor, tensor.t())

# feature extractor model (vgg19)
class VGGFeatures(nn.Module):
    """
    Extract both content and style features from VGG19
    pretrained on ImageNet
    """
    def __init__(self):
        super(VGGFeatures, self).__init__()

        # first 29 layers (up to conv5_1) are sufficient
        self.vgg = models.vgg19(pretrained=True).features[:29].to(device).eval()
        for param in self.vgg.parameters():
            param.requires_grad = False  # freeze weights

        # layer name mapping
        self.layers = {
            "0": "conv1_1",
            "5": "conv2_1",
            "10": "conv3_1",
            "19": "conv4_1",
            "21": "conv4_2",  # for content
            "28": "conv5_1"
        }

    def forward(self, x):
        features = {}
        for name, layer in self.vgg._modules.items():
            x = layer(x)
            if name in self.layers:  # save selected layers
                features[self.layers[name]] = x

        return features
    
# complete style transfer loop
def run_style_transfer(content_img,   # image we want to transform (content)
                       style_img,     # image providing the style
                       steps=2000,    # number of iterations
                       style_weight=1e6,   # style loss weight
                       content_weight=1): # content loss weight

    # initialize target tensor from content image and make it optimizable
    target = content_img.clone().requires_grad_(True).to(device)
    optimizer = optim.Adam([target], lr=0.003)
    model = VGGFeatures()  # fixed feature extractor

    for step in tqdm(range(steps)):
        target_features = model(target)        # current target features
        content_features = model(content_img)  # content reference
        style_features = model(style_img)      # fixed style reference

        # content loss – only conv4_2 activations
        content_loss = torch.mean(
            (target_features["conv4_2"] - content_features["conv4_2"]) ** 2
        )

        # style loss: gram matrix distance for each selected layer
        style_loss = 0
        for layer in ["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"]:
            target_feature = target_features[layer]
            style_feature = style_features[layer]
            target_gram = gram_matrix(target_feature)
            style_gram = gram_matrix(style_feature)
            layer_loss = torch.mean((target_gram - style_gram) ** 2)
            style_loss += layer_loss
        
        # total loss
        total_loss = content_weight * content_loss + style_weight * style_loss

        optimizer.zero_grad()
        total_loss.backward()  # backpropagation updates target tensor
        optimizer.step()

        if step % 500 == 0:
            print(f"Step: {step}, total loss: {total_loss.item():.2f}")

    return target

# application
content = load_image("content.jpg")
style = load_image("style.png", shape=tuple(content.shape[-2:]))  # style image (same HxW)

output = run_style_transfer(content, style)

# visualize result
plt.figure(figsize=(10, 5))
plt.imshow(im_convert(output))
plt.title("style transfer result")
plt.axis("off")
plt.show()