import functools
import logging
import torch
import torch.nn as nn
from torch.nn import init

logger = logging.getLogger('base')
####################
# initialize
####################


def weights_init_normal(m, std=0.02):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.normal_(m.weight.data, 1.0, std)  # BN also uses norm
        init.constant_(m.bias.data, 0.0)


def weights_init_kaiming(m, scale=1):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def weights_init_orthogonal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def init_weights(net, init_type='kaiming', scale=1, std=0.02):
    # scale for 'kaiming', std for 'normal'.
    logger.info('Initialization method [{:s}]'.format(init_type))
    if init_type == 'normal':
        weights_init_normal_ = functools.partial(weights_init_normal, std=std)
        net.apply(weights_init_normal_)
    elif init_type == 'kaiming':
        weights_init_kaiming_ = functools.partial(
            weights_init_kaiming, scale=scale)
        net.apply(weights_init_kaiming_)
    elif init_type == 'orthogonal':
        net.apply(weights_init_orthogonal)
    else:
        raise NotImplementedError(
            'initialization method [{:s}] not implemented'.format(init_type))


####################
# define network
####################


# Generator
def define_G(opt):
    model_opt = opt['model']
    if model_opt['which_model_G'] == 'ddpm':
        from .ddpm_modules import diffusion, unet
    elif model_opt['which_model_G'] == 'sr3':
        from .sr3_modules import diffusion, unet
    elif model_opt['which_model_G'] == 'trans':
        from .ddpm_trans_modules import diffusion, unet
    elif model_opt['which_model_G'] == 'trans_div':
        from .ddpm_modules import diffusion, unet_backup
    if ('norm_groups' not in model_opt['unet']) or model_opt['unet']['norm_groups'] is None:
        model_opt['unet']['norm_groups']=32
    if model_opt['which_model_G'] == 'trans_div':
        model = unet_backup.DiT(depth=12, in_channels=6, hidden_size=384, patch_size=4, num_heads=6, input_size=128)
    else:
        model = unet.UNet(
            in_channel=model_opt['unet']['in_channel'],
            out_channel=model_opt['unet']['out_channel'],
            norm_groups=model_opt['unet']['norm_groups'],
            inner_channel=model_opt['unet']['inner_channel'],
            channel_mults=model_opt['unet']['channel_multiplier'],
            attn_res=model_opt['unet']['attn_res'],
            res_blocks=model_opt['unet']['res_blocks'],
            dropout=model_opt['unet']['dropout'],
            image_size=model_opt['diffusion']['image_size']
        )
    diffusion_kwargs = dict(
        image_size=model_opt['diffusion']['image_size'],
        channels=model_opt['diffusion']['channels'],
        loss_type='l1',    # L1 or L2
        conditional=model_opt['diffusion']['conditional'],
        schedule_opt=model_opt['beta_schedule']['train']
    )
    latent_opt = model_opt['latent']
    if latent_opt and latent_opt.get('enabled', False) and latent_opt.get('type', 'vae') == 'wavelet':
        # Wavelet diffusion: diffusion runs on lossless Haar wavelet bands (no VAE, no weights)
        from .latent import LatentGaussianDiffusion
        from .wavelet import HaarTransform
        logger.info('Wavelet diffusion: Haar transform, 12 bands, 2x downsampling (lossless)')
        netG = LatentGaussianDiffusion(model, HaarTransform(), **diffusion_kwargs)
    elif latent_opt and latent_opt.get('enabled', False):
        # Latent Diffusion: diffusion runs on frozen-VAE latents instead of RGB pixels
        from .latent import FrozenVAE, LatentGaussianDiffusion
        vae = FrozenVAE(pretrained=latent_opt.get('pretrained', 'stabilityai/sd-vae-ft-mse'),
                        subfolder=latent_opt.get('subfolder'),
                        scale_factor=latent_opt.get('scale_factor'),
                        shift_factor=latent_opt.get('shift_factor'),
                        use_mean=latent_opt.get('use_mean', True))
        logger.info('Latent diffusion: VAE [{}], {} latent channels, {}x downsampling, scale {:.5f}, shift {:.5f}'.format(
            latent_opt.get('pretrained'), vae.latent_channels, vae.downsample, vae.scale_factor, vae.shift_factor))
        netG = LatentGaussianDiffusion(model, vae, **diffusion_kwargs)
    else:
        netG = diffusion.GaussianDiffusion(model, **diffusion_kwargs)
    # if opt['phase'] == 'train':
    #     # init_weights(netG, init_type='kaiming', scale=0.1)
    #     init_weights(netG, init_type='orthogonal')
    if opt['gpu_ids'] and opt['distributed']:
        assert torch.cuda.is_available()
        netG = nn.DataParallel(netG)
    return netG
