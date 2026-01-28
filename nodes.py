from __future__ import annotations

import colorsys
import os
import sys
from dataclasses import dataclass

import comfy.utils
import folder_paths
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Import from local module (inlined from original Pixelization repo)
from .pixelization_models import define_G, MLP_code

# HuggingFace model repository
HUGGINGFACE_REPO = "ashleykleynhans/pixelization"

# Model filenames
MODEL_FILES = {
    "pixelart_vgg19": "pixelart_vgg19.pth",
    "160_net_G_A": "160_net_G_A.pth",
    "alias_net": "alias_net.pth",
}

# Register the Pixelization models folder with ComfyUI
MODELS_DIR = os.path.join(folder_paths.models_dir, "Pixelization")
os.makedirs(MODELS_DIR, exist_ok=True)


def get_model_path(model_key: str) -> str:
    """Get the path for a model file, downloading if necessary."""
    filename = MODEL_FILES[model_key]
    model_path = os.path.join(MODELS_DIR, filename)

    if not os.path.exists(model_path):
        print(f"[Pixelization] Downloading {filename} from HuggingFace...")
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id=HUGGINGFACE_REPO,
                filename=filename,
                local_dir=MODELS_DIR,
                local_dir_use_symlinks=False,
            )
            print(f"[Pixelization] Downloaded {filename}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to download {filename} from HuggingFace. "
                f"Please install huggingface_hub: pip install huggingface_hub\n"
                f"Or manually download from https://huggingface.co/{HUGGINGFACE_REPO}\n"
                f"Error: {e}"
            )

    return model_path


def has_mps() -> bool:
    if sys.platform != "darwin":
        return False
    return torch.backends.mps.is_available()


def get_cuda_device_string():
    return "cuda"


def get_optimal_device_name():
    if torch.cuda.is_available():
        return get_cuda_device_string()

    if has_mps():
        return "mps"

    return "cpu"


def get_optimal_device():
    return torch.device(get_optimal_device_name())


class TorchHijackForC2pGen:
    """Hijacks torch.load calls from c2pGen to redirect model paths."""

    def __getattr__(self, item):
        if item == "load":
            return self.load

        if hasattr(torch, item):
            return getattr(torch, item)

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")

    def load(self, filename, *args, **kwargs):
        # Redirect the hardcoded VGG path to our model path
        if filename == "./pixelart_vgg19.pth":
            filename = get_model_path("pixelart_vgg19")

        kwargs.setdefault("map_location", get_optimal_device())
        return torch.load(filename, *args, **kwargs)


# Patch the torch reference in c2pGen module
from .pixelization_models import c2pGen
c2pGen.torch = TorchHijackForC2pGen()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # Ensure all models are downloaded
        path_pixelart_vgg19 = get_model_path("pixelart_vgg19")
        path_160_net_G_A = get_model_path("160_net_G_A")
        path_alias_net = get_model_path("alias_net")

        with torch.no_grad():
            gpu_ids = [0] if torch.cuda.is_available() else []
            self.G_A_net = define_G(3, 3, 64, "c2pGen", "instance", False, "normal", 0.02, gpu_ids)
            self.alias_net = define_G(3, 3, 64, "antialias", "instance", False, "normal", 0.02, gpu_ids)

            device = get_optimal_device()
            G_A_state = torch.load(path_160_net_G_A, map_location=device)
            model_to_load_G_A = self.G_A_net.module if isinstance(self.G_A_net, torch.nn.DataParallel) else self.G_A_net
            model_to_load_G_A.load_state_dict(G_A_state)

            alias_state = torch.load(path_alias_net, map_location=device)
            model_to_load_alias = self.alias_net.module if isinstance(self.alias_net, torch.nn.DataParallel) else self.alias_net
            model_to_load_alias.load_state_dict(alias_state)


def rescale_image(img):
    """
    Preprocess the image for pixelization.

    Crops the image to a size that is divisible by 4.
    """
    orig_width, orig_height = img.size

    new_width = int(round(orig_width / 4) * 4)
    new_height = int(round(orig_height / 4) * 4)

    left = (orig_width - new_width) // 2
    top = (orig_height - new_height) // 2
    right = left + new_width
    bottom = top + new_height

    img = img.crop((left, top, right, bottom))

    trans = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    return trans(img)[None, :, :, :]


@dataclass
class PixelizationOptions:
    pixel_size: int = 4  # Size of pixelation
    upscale_after: bool = True  # Upscale the pixelized image after processing
    original_img: Image.Image | None = None  # Original image for color copying
    copy_hue: bool = False  # Copy hue from the original image
    copy_sat: bool = False  # Copy saturation from the original image
    copy_val: bool = False  # Copy value (brightness) from the original image
    scale_value: float = 1.0  # Scale value for the pixelization (not used in this implementation)
    restore_dark: int = 15  # Restore dark pixels
    restore_bright: int = 1  # Restore bright pixels


def to_image(tensor, options: PixelizationOptions):
    img = tensor.data[0].cpu().float().numpy()
    img = (np.transpose(img, (1, 2, 0)) + 1) / 2.0 * 255.0
    img = img.astype(np.uint8)
    img = Image.fromarray(img)

    width = img.size[0] // 4
    height = img.size[1] // 4
    img = img.resize((width, height), resample=Image.Resampling.NEAREST)

    if options.original_img and (options.copy_hue or options.copy_sat):
        original_img = options.original_img.resize((width, height), resample=Image.Resampling.NEAREST)
        img = color_image(img, original_img, options)

    if options.upscale_after:
        img = img.resize(
            (
                img.size[0] * options.pixel_size,
                img.size[1] * options.pixel_size,
            ),
            resample=Image.Resampling.NEAREST,
        )

    return img


def color_image(img, original_img, options: PixelizationOptions):
    """
    Color the pixelized image based on the original image's hue and saturation.
    """
    img = img.convert("RGB")
    original_img = original_img.convert("RGB")

    colored_img = Image.new("RGB", img.size)

    for x in range(img.width):
        for y in range(img.height):
            pixel = original_img.getpixel((x, y))
            r, g, b = pixel
            original_h, original_s, original_v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)

            pixel = img.getpixel((x, y))
            r, g, b = pixel
            h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)

            if options.copy_val:
                if v < 0.5:
                    v = v * (100 - options.restore_dark) / 100 + original_v * options.restore_dark / 100
                else:
                    v = v * (100 - options.restore_bright) / 100 + original_v * options.restore_bright / 100

            r, g, b = colorsys.hsv_to_rgb(
                original_h if options.copy_hue else h,
                original_s if options.copy_sat else s,
                v,
            )
            colored_img.putpixel((x, y), (int(r * 255), int(g * 255), int(b * 255)))

    return colored_img


def tensor2pil(image):
    return Image.fromarray(np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8))


def pil2tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)


class Pixelization:
    def __init__(self):
        self.model = Model()
        self.device = get_optimal_device()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pixel_size": ("INT", {"default": 4, "min": 1, "max": 32}),
                "upscale_after": ("BOOLEAN", {"default": True}),
                "copy_hue": ("BOOLEAN", {"default": False}),
                "copy_sat": ("BOOLEAN", {"default": False}),
                "copy_val": ("BOOLEAN", {"default": False}),
                "restore_dark": ("INT", {"default": 15, "min": 0, "max": 100}),
                "restore_bright": ("INT", {"default": 1, "min": 0, "max": 100}),
            }
        }

    RETURN_TYPES = ("IMAGE",)

    FUNCTION = "pixelize"

    CATEGORY = "postprocessing/Effects"

    DESCRIPTION = "\n".join(
        [
            "Pixelization node for ComfyUI, based on the 'Make Your Own Sprites' paper.",
            "This node pixelizes images using a pre-trained model and allows for color copying from the original image.",
            "",
            "* upscale_after: If true, the pixelized image will be upscaled after processing with NEAREST resampling.",
            "* copy_hue: Copy the hue from the original image when pixelizing.",
            "* copy_sat: Copy the saturation from the original image when pixelizing.",
            "* copy_val: Copy the value (brightness) from the original image when pixelizing.",
            "* restore_dark: Restore dark pixels by a percentage (0-100) of the original image's value.",
            "* restore_bright: Restore bright pixels by a percentage (0-100) of the original image's value.",
        ]
    )

    OUTPUT_IS_LIST = (True,)
    OUTPUT_NODE = False

    async def run_pixelization(self, image, options):
        image = image.resize((image.width * 4 // options.pixel_size, image.height * 4 // options.pixel_size))
        G_A_net_model = self.model.G_A_net.module if isinstance(self.model.G_A_net, torch.nn.DataParallel) else self.model.G_A_net

        with torch.no_grad():
            in_t = rescale_image(image).to(self.device)

            code = torch.asarray(MLP_code, device=self.device).reshape((1, 256, 1, 1))
            adain_params = G_A_net_model.MLP(code)

            feature = G_A_net_model.RGBEnc(in_t)
            images = G_A_net_model.RGBDec(feature, adain_params)
            out_t = self.model.alias_net(images)

            image = to_image(out_t, options)

        image = pil2tensor(image)

        return image

    async def pixelize(
        self,
        image,
        pixel_size,
        upscale_after,
        copy_hue,
        copy_sat,
        copy_val,
        restore_dark,
        restore_bright,
    ):
        self.model.to(self.device)

        tensor = image * 255
        tensor = np.array(tensor, dtype=np.uint8)

        progressbar = comfy.utils.ProgressBar(tensor.shape[0])
        all_images = []
        for i in range(tensor.shape[0]):
            image = Image.fromarray(tensor[i])

            pixelize_options = PixelizationOptions(
                pixel_size=pixel_size,
                upscale_after=upscale_after,
                original_img=image,
                copy_hue=copy_hue,
                copy_sat=copy_sat,
                copy_val=copy_val,
                restore_dark=restore_dark,
                restore_bright=restore_bright,
            )

            all_images.append(await self.run_pixelization(image, pixelize_options))
            progressbar.update(1)

        return (all_images,)
