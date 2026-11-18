Week 4 - Diffusion Models

Diffusion models generate images by learning to reverse a gradual noising process. The forward process adds a small amount of Gaussian noise over many steps until the image becomes pure noise. A neural network, usually a U-Net or a transformer, is trained to predict the noise that was added at a given step (DDPM, Ho et al., 2020). Generation starts from random noise and removes it step by step.

Latent diffusion (Stable Diffusion, Rombach et al., 2022) runs the diffusion process in the compressed latent space of an autoencoder instead of in pixel space, which makes training and sampling far cheaper.

Text conditioning: the prompt is encoded by a text encoder such as CLIP, and the denoising network attends to it through cross-attention. Classifier-free guidance strengthens prompt adherence by combining the conditional and the unconditional prediction; a higher guidance scale follows the prompt more closely at the cost of diversity.

Speed: the original DDPM needed up to a thousand denoising steps. Faster samplers such as DDIM reduce this to tens of steps. Rectified flow models, used in Stable Diffusion 3, learn straighter paths between noise and data, so even fewer steps are needed.

Compared with GANs, diffusion models train more stably and cover the data distribution better, with less mode collapse. Their sampling is slower, because generation is an iterative process instead of a single forward pass.
