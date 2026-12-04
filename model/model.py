import copy
import logging
from collections import OrderedDict
import torch.nn.functional as F
import torch
import torch.nn as nn
import os
import model.networks as networks
from .base_model import BaseModel
# from .ddpm_trans_modules.style_loss import LossNetwork
logger = logging.getLogger('base')



class DDPM(BaseModel):
    SKIP_PREFIXES = ('style_loss.',)  # frozen, unused sub-networks left out of checkpoints

    def __init__(self, opt):
        super(DDPM, self).__init__(opt)
        # define network and load pretrained models
        self.netG = self.set_device(networks.define_G(opt))
        # self.netG_air = self.set_device(networks.define_G(opt))
        # self.dis_water = self.set_device(D2())
        # self.dis_air = self.set_device(D2())
        self.schedule_phase = None

        # set loss and load resume state
        self.set_loss()
        self.loss_func = nn.MSELoss(reduction='sum').to(self.device)
        # self.loss_style = LossNetwork().to(self.device)
        # self.style_loss = VGGPerceptualLoss().to(self.device)
        self.set_new_noise_schedule(
            opt['model']['beta_schedule']['train'], schedule_phase='train')
        if self.opt['phase'] == 'train':
            self.netG.train()
            # self.netG_air.train()
            # self.dis_water.train()
            # self.dis_air.train()
            # find the parameters to optimize
            if opt['model']['finetune_norm']:
                optim_params = []
                for k, v in self.netG.named_parameters():
                    v.requires_grad = False
                    if k.find('transformer') >= 0:
                        v.requires_grad = True
                        v.data.zero_()
                        optim_params.append(v)
                        logger.info(
                            'Params [{:s}] initialized to 0 and will optimize.'.format(k))
            else:
                optim_params = list(self.netG.parameters())
                # optim_params = list(self.netG.parameters()) + list(self.netG_air.parameters())
                # optim_params_dis = list(self.dis_air.parameters()) + list(self.dis_water.parameters())

            self.optG = torch.optim.Adam(
                optim_params, lr=opt['train']["optimizer"]["lr"])
            # self.optD = torch.optim.Adam(
            #     optim_params_dis, lr=opt['train']["optimizer"]["lr"])
            self.log_dict = OrderedDict()

        # ---- EMA: exponential moving average of the UNet (denoise_fn) weights ----
        # enabled with "train": {"ema_scheduler": {"enabled": true, ...}}; off when the flag is missing
        ema_opt = opt['train']['ema_scheduler'] if opt['train'] else None
        self.use_ema = bool(ema_opt and ema_opt.get('enabled', False))
        self.netG_ema = None
        if self.use_ema:
            self.ema_decay = float(ema_opt.get('ema_decay', 0.9999))
            self.ema_start = int(ema_opt.get('step_start_ema', 5000))
            self.ema_every = int(ema_opt.get('update_ema_every', 1))
            if self.opt['phase'] == 'train':  # testing loads the EMA weights straight into netG instead
                self.netG_ema = copy.deepcopy(self._net().denoise_fn).eval().requires_grad_(False)
            logger.info('EMA enabled: decay {}, start at step {}, update every {} step(s)'.format(
                self.ema_decay, self.ema_start, self.ema_every))
        self.load_network()
        self.ema_step = self.begin_step  # continues correctly when resuming
        self.print_network()

    def _net(self):
        return self.netG.module if isinstance(self.netG, nn.DataParallel) else self.netG

    @torch.no_grad()
    def _update_ema(self):
        if self.netG_ema is None:
            return
        self.ema_step += 1
        src = list(self._net().denoise_fn.parameters())
        dst = list(self.netG_ema.parameters())
        if self.ema_step < self.ema_start:          # warm-up: EMA simply follows the model
            for d, s in zip(dst, src):
                d.copy_(s)
        elif self.ema_step % self.ema_every == 0:   # ema = decay * ema + (1 - decay) * model
            torch._foreach_lerp_(dst, src, 1.0 - self.ema_decay)
        for d, s in zip(self.netG_ema.buffers(), self._net().denoise_fn.buffers()):
            d.copy_(s)


    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def feed_data(self, data):
        self.data = self.set_device(data)

    def optimize_parameters(self, flag=None):
        # need to average in multi-gpu
        if flag is None:

            self.optG.zero_grad()
            l_pix = self.netG(self.data, flag=None)

            l_pix.backward()
            self.optG.step()
            self._update_ema()
            # print('single mse:', l_pix.item())
            # set log
            self.log_dict['l_pix'] = l_pix.item()

    def optimize_parameters2(self):
        # need to average in multi-gpu
        self.optG.zero_grad()
        l_pix = self.netG(self.data)
        # need to average in multi-gpu
        b, c, h, w = self.data['HR'].shape
        l_pix = l_pix.sum() / int(b * c * h * w)
        l_pix.backward()
        self.optG.step()

        # set log
        self.log_dict['l_pix'] = l_pix.item()


    def test(self, cand=None, continous=False):
        net = self._net()
        orig = None
        if self.netG_ema is not None:  # during training: sample with the EMA weights
            orig, net.denoise_fn = net.denoise_fn, self.netG_ema
        self.netG.eval()
        try:
            self.SR = self._sample(cand, continous)
        finally:
            if orig is not None:       # put the training weights back before switching to train mode
                net.denoise_fn = orig
                self.netG_ema.eval()
            self.netG.train()

    def _sample(self, cand=None, continous=False):
        # optional fast sampler selected in the config: "model": {"sampler": {"type": "dpm++", ...}}
        # no "sampler" block (or type "ddim_paper") keeps the original behaviour exactly
        s = self.opt['model']['sampler']
        if cand is None and s and s.get('type', 'ddim_paper') != 'ddim_paper':
            from model.dpm_solver import super_resolution as fast_sr
            return fast_sr(self._net(), self.data, continous, sampler=s['type'], steps=s.get('steps', 10),
                           order=s.get('order', 2), skip_type=s.get('skip_type', 'time_uniform'))
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                return self.netG.module.super_resolution(
                    self.data, continous)
            # n = None
            # self.temp, miu, var = self.netG_air.super_resolution(
            #     self.data, continous, flag='style', n=n)
            return self.netG.super_resolution(
                self.data, continous, cand=cand)

    def sample(self, batch_size=1, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.SR = self.netG.module.sample(batch_size, continous)
            else:
                self.SR = self.netG.sample(batch_size, continous)
        self.netG.train()

    def set_loss(self):
        if isinstance(self.netG, nn.DataParallel):
            self.netG.module.set_loss(self.device)
        else:
            self.netG.set_loss(self.device)

    def set_new_noise_schedule(self, schedule_opt, schedule_phase='train'):
        if self.schedule_phase is None or self.schedule_phase != schedule_phase:
            self.schedule_phase = schedule_phase
            if isinstance(self.netG, nn.DataParallel):
                self.netG.module.set_new_noise_schedule(
                    schedule_opt, self.device)
            else:
                self.netG.set_new_noise_schedule(schedule_opt, self.device)


    def get_current_log(self):
        return self.log_dict

    def get_current_visuals(self, need_LR=True, sample=False):
        out_dict = OrderedDict()
        if sample:
            out_dict['SAM'] = self.SR.detach().float().cpu()
        else:
            out_dict['SR'] = self.SR.detach().float().cpu()
            out_dict['INF'] = self.data['SR'].detach().float().cpu()
            out_dict['HR'] = self.data['HR'].detach().float().cpu()
            if need_LR and 'LR' in self.data:
                out_dict['LR'] = self.data['LR'].detach().float().cpu()
            else:
                out_dict['LR'] = out_dict['INF']
        return out_dict

    def print_network(self):
        s, n = self.get_network_description(self.netG)
        if isinstance(self.netG, nn.DataParallel):
            net_struc_str = '{} - {}'.format(self.netG.__class__.__name__,
                                             self.netG.module.__class__.__name__)
        else:
            net_struc_str = '{}'.format(self.netG.__class__.__name__)

        logger.info(
            'Network G structure: {}, with parameters: {:,d}'.format(net_struc_str, n))
        logger.info(s)

    def save_network(self, epoch, iter_step):
        gen_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_gen.pth'.format(iter_step, epoch))
        opt_path = os.path.join(
            self.opt['path']['checkpoint'], 'I{}_E{}_opt.pth'.format(iter_step, epoch))
        # gen
        network = self.netG
        if isinstance(self.netG, nn.DataParallel):
            network = network.module
        # the VGG 'style_loss' network is fixed ImageNet weights and never used in the loss,
        # so it is not saved (saves ~30 MB per checkpoint)
        state_dict = {key: param.cpu() for key, param in network.state_dict().items()
                      if not key.startswith(self.SKIP_PREFIXES)}
        torch.save(state_dict, gen_path)
        # EMA weights of the UNet (used for testing), next to the regular weights
        if self.netG_ema is not None:
            ema_path = os.path.join(
                self.opt['path']['checkpoint'], 'I{}_E{}_ema.pth'.format(iter_step, epoch))
            torch.save({k: v.cpu() for k, v in self.netG_ema.state_dict().items()}, ema_path)
        # opt
        opt_state = {'epoch': epoch, 'iter': iter_step,
                     'scheduler': None, 'optimizer': None}
        opt_state['optimizer'] = self.optG.state_dict()
        torch.save(opt_state, opt_path)

        logger.info(
            'Saved model in [{:s}] ...'.format(gen_path))

    def load_network(self):
        load_path = self.opt['path']['resume_state']
        if load_path is not None:
            logger.info(
                'Loading pretrained model for G [{:s}] ...'.format(load_path))
            gen_path = '{}_gen.pth'.format(load_path)
            opt_path = '{}_opt.pth'.format(load_path)
            # gen
            network = self.netG
            if isinstance(self.netG, nn.DataParallel):
                network = network.module
            # accepts old checkpoints (with VGG weights) and new ones (without);
            # any other missing/unexpected key is still an error, as before
            missing, unexpected = network.load_state_dict(torch.load(gen_path), strict=False)
            missing = [k for k in missing if not k.startswith(self.SKIP_PREFIXES)]
            unexpected = [k for k in unexpected if not k.startswith(self.SKIP_PREFIXES)]
            if (missing or unexpected) and not self.opt['model']['finetune_norm']:
                raise RuntimeError('Checkpoint {} does not match the model. Missing: {} Unexpected: {}'.format(
                    gen_path, missing, unexpected))
            # EMA weights
            if self.use_ema:
                ema_path = '{}_ema.pth'.format(load_path)
                if os.path.exists(ema_path):
                    ema_sd = torch.load(ema_path)
                    if self.netG_ema is not None:   # resuming training: keep both copies
                        self.netG_ema.load_state_dict(ema_sd, strict=True)
                    else:                           # testing: sample with the EMA weights
                        network.denoise_fn.load_state_dict(ema_sd, strict=True)
                    logger.info('Loaded EMA weights [{:s}]'.format(ema_path))
                else:
                    logger.warning('EMA is enabled but [{:s}] does not exist: using the regular '
                                   'weights instead'.format(ema_path))
                    if self.netG_ema is not None:
                        self.netG_ema.load_state_dict(network.denoise_fn.state_dict())

            # load_part_of_model(network, gen_path, s=(not self.opt['model']['finetune_norm']))
            if self.opt['phase'] == 'train':
                # optimizer
                opt = torch.load(opt_path)
                self.optG.load_state_dict(opt['optimizer'])
                self.begin_step = opt['iter']
                self.begin_epoch = opt['epoch']
