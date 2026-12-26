"""PSNR and LPIPS of the saved reconstructions in assets/reconstructions/."""

import argparse
import os
import cv2
import lpips
import torch
import numpy as np

from ..utils import get_device
from .metrics import psnr

IMAGE_SIZES = {'mnist': 28, 'cifar': 32}


def get_images(images_list, img_size=28, device='cpu'):
    images = []
    for image_path in images_list:
        image = cv2.imread(image_path)
        image = cv2.resize(image, (img_size, img_size))
        image = image.astype(np.float32) / 255
        image = torch.from_numpy(image)
        image = image.permute(2, 0, 1)
        images.append(image)
    images = torch.stack(images).to(device)
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='mnist', choices=list(IMAGE_SIZES))
    parser.add_argument('--cpu', action='store_true', help='Use cpu')
    args = parser.parse_args()
    device = get_device(use_cuda=not args.cpu)
    lpips_loss = lpips.LPIPS(net='vgg', spatial=False).to(device)

    reconstruction_dir = os.path.join('assets', 'reconstructions')
    folders = [os.path.join(reconstruction_dir, f'{args.dataset}_{name}') for name in ('gt', 'ig', 'ours')]
    # An image has the same file name in the three folders
    filenames = sorted(filename for filename in os.listdir(folders[0]) if filename.endswith('.png'))
    x, y, z = [get_images([os.path.join(folder, filename) for filename in filenames],
                          IMAGE_SIZES[args.dataset], device) for folder in folders]
    with torch.no_grad():
        lpips_score = lpips_loss(y, x).squeeze().mean()
        lpips_score2 = lpips_loss(z, x).squeeze().mean()
        psnr1 = psnr(y, x)
        psnr2 = psnr(z, x)
    print('LPIPS: IG-%.2f; Ours-%.2f' % (lpips_score.item(), lpips_score2.item()))
    print('PSNR: IG-%.2f; Ours-%.2f' % (psnr1, psnr2))


if __name__ == '__main__':
    main()
