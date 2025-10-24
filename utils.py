from __future__ import absolute_import, division, print_function
import torch.distributed as dist
import os
import logging
from math import log10, sqrt
import torch
import torch.optim.lr_scheduler as lr_scheduler
# import argparse

''''
class Logger:
class Parser:
'''
class Parser:
    def __init__(self, parser):
        self.__parser = parser
        self.__args = parser.parse_args()

    def get_parser(self):
        return self.__parser

    def get_arguments(self):
        return self.__args

    def write_args(self):
        params_dict = vars(self.__args)

        log_dir = os.path.join(params_dict['dir_log'])
        args_name = os.path.join(log_dir, 'args.txt')

        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        with open(args_name, 'wt') as args_fid:
            args_fid.write('----' * 10 + '\n')
            args_fid.write('{0:^40}'.format('PARAMETER TABLES') + '\n')
            args_fid.write('----' * 10 + '\n')
            for k, v in sorted(params_dict.items()):
                args_fid.write('{}'.format(str(k)) + ' : ' + ('{0:>%d}' % (35 - len(str(k)))).format(str(v)) + '\n')
            args_fid.write('----' * 10 + '\n')

    def print_args(self, name='PARAMETER TABLES'):
        params_dict = vars(self.__args)

        print('----' * 10)
        print('{0:^40}'.format(name))
        print('----' * 10)
        for k, v in sorted(params_dict.items()):
            if '__' not in str(k):
                print('{}'.format(str(k)) + ' : ' + ('{0:>%d}' % (35 - len(str(k)))).format(str(v)))
        print('----' * 10)


class Logger:
    def __init__(self, info=logging.INFO, name=__name__):
        logger = logging.getLogger(name)
        logger.setLevel(info)

        self.__logger = logger

    def get_logger(self, handler_type='stream_handler'):
        if handler_type == 'stream_handler':
            handler = logging.StreamHandler()
            log_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(log_format)
        else:
            handler = logging.FileHandler('utils.log')

        self.__logger.addHandler(handler)

        return self.__logger

def set_requires_grad(nets, requires_grad=False):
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

def save(dir_chck, model, optimizer, epoch, losslogger):
    if not os.path.exists(dir_chck):
        os.makedirs(dir_chck)

    torch.save({'model': model.state_dict(),
                'optim': optimizer.state_dict(),
                'losslogger': losslogger},
               '%s/model_epoch%04d.pth' % (dir_chck, epoch))


def load(dir_chck, distributed, local_rank, model, optimizer=[], epoch=[], mode='train'):

    if not os.path.exists(dir_chck) or not os.listdir(dir_chck):
        epoch = 0
        if mode == 'train':
            return model, optimizer, epoch
        elif mode == 'test':
            return model, epoch

    if not epoch:
        ckpt = os.listdir(dir_chck)
        ckpt.sort()
        epoch = int(ckpt[-1].split('epoch')[1].split('.pth')[0])
    if distributed:
        map_location = {'cuda:%d' % 0: 'cuda:%d' % local_rank}
        dict_net = torch.load('%s/model_epoch%04d.pth' % (dir_chck, epoch), map_location=map_location)
    else:
        dict_net = torch.load('%s/model_epoch%04d.pth' % (dir_chck, epoch))
 
    print('Loaded %dth network' % epoch)
    
    if mode == 'train':
        model.load_state_dict(dict_net['model'])
        optimizer.load_state_dict(dict_net['optim'])
        losslogger = dict_net['losslogger']

        return model, optimizer, epoch, losslogger

    elif mode == 'test':
        model.load_state_dict(dict_net['model'])
        losslogger = dict_net['losslogger']

        return model, losslogger

def mse_loss(input, target, mask):
    return torch.mean((mask[None,None,...]*(input - target)).abs().square())

def normalized_mse_loss(input, target):
    target_norm=torch.mean((target).abs().square())
    return torch.mean((input - target).abs().square())/target_norm

def PSNR(original, compressed):
    mse = np.mean((original - compressed) ** 2)
    if(mse == 0):  # MSE is zero means no noise is present in the signal .
                  # Therefore PSNR have no importance.
        return 100
    max_pixel = 1
    psnr = 20 * log10(max_pixel / sqrt(mse))
    return psnr

def get_scheduler(optimizer, opt):
    """Return a learning rate scheduler

    Parameters:
        optimizer          -- the optimizer of the network
        opt (option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions．　
                              opt.lr_policy is the name of learning rate policy: linear | step | plateau | cosine

    For 'linear', we keep the same learning rate for the first <opt.n_epochs> epochs
    and linearly decay the rate to zero over the next <opt.n_epochs_decay> epochs.
    For other schedulers (step, plateau, and cosine), we use the default PyTorch schedulers.
    See https://pytorch.org/docs/stable/optim.html for more details.
    """
    if opt.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + opt.epoch_count - opt.n_epochs) / float(opt.n_epochs_decay + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif opt.lr_policy == 'cosine':
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.n_epochs, eta_min=0)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', opt.lr_policy)
    return scheduler


def append_index(dir_result, fileset, step=False):
    index_path = os.path.join(dir_result, "index.html")
    if os.path.exists(index_path):
        index = open(index_path, "a")
    else:
        index = open(index_path, "w")
        index.write("<html><body><table><tr>")
        if step:
            index.write("<th>step</th>")
        for key, value in fileset.items():
            index.write("<th>%s</th>" % key)
        index.write('</tr>')

    # for fileset in filesets:
    index.write("<tr>")

    if step:
        index.write("<td>%d</td>" % fileset["step"])
    index.write("<td>%s</td>" % fileset["name"])

    del fileset['name']

    for key, value in fileset.items():
        index.write("<td><img src='images/%s'></td>" % value)

    index.write("</tr>")
    return index_path


def add_plot(output, label, writer, epoch=[], ylabel='Density', xlabel='Radius', namescope=[]):
    fig, ax = plt.subplots()

    ax.plot(output.transpose(1, 0).detach().numpy(), '-')
    ax.plot(label.transpose(1, 0).detach().numpy(), '--')

    ax.set_xlim(0, 400)

    ax.grid(True)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)

    writer.add_figure(namescope, fig, epoch)

def inverse_layer_l2(PSF, mu, x):
    # print(x.shape,PSF.shape)
    # x(batch*num*channel*W*H) PSF(batch*num*channel*W*H)
    x_rfft = torch.fft.rfft2(x)
    PSF_rfft = torch.fft.rfft2(PSF)
    filter_invabsPSF = torch.square(torch.abs(PSF_rfft)) + mu
    conv_rfft1 = x_rfft * torch.conj(PSF_rfft)
    conv_rfft2 = conv_rfft1 / filter_invabsPSF
    conv = torch.fft.ifftshift(torch.fft.irfft2(conv_rfft2),dim=(-2,-1))
    return conv

def forward_simulation(x,PSF,mask):
    #x:batchsize*3*1024*1024 masks:1024*1024 PSF:1*3*1024*1024
    x_fft = torch.fft.fftshift(torch.fft.rfft2(x), dim=(-2,-1))
    PSF_fft = torch.fft.fftshift(torch.fft.rfft2(PSF), dim=(-2,-1))
    conv_fft = torch.fft.ifftshift(x_fft*PSF_fft,dim=(-2,-1))
    conv = torch.fft.irfft2(conv_fft)*mask[None,None,...]
    return conv

def Finverse_layer_l2(masks,PSF, mu, x):
    # x(batch*channel*W*H), mask(W*H)
    mask = masks[None, None, ...]
    PSF_fft = torch.fft.fftshift(torch.fft.fft2(PSF), dim=(-2,-1))
    filter_invabsPSF = mask * torch.square(torch.abs(PSF_fft)) + mu
    conv_fft1 = x * torch.conj(PSF_fft)
    conv_fft2 = torch.fft.fftshift(conv_fft1 / filter_invabsPSF, dim=(-2,-1))
    conv = torch.fft.ifftshift(torch.fft.ifft2(conv_fft2), dim=(-2,-1))
    return conv

def Fforward_simulation(x,PSF,mask):
    #x:batchsize*3*1024*1024 masks:1024*1024 PSF:1*3*1024*1024
    x_fft = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2,-1))
    PSF_fft = torch.fft.fftshift(torch.fft.fft2(PSF), dim=(-2,-1))
    conv_fft = x_fft*PSF_fft*mask[None,None,...]
    return conv_fft

def linear_normalize(tmp):
    return (tmp-tmp.min())/(tmp.max()-tmp.min())

def crop_center(img, cropsize):
    image_shape = img.shape
    startx = image_shape[-1] // 2 - (cropsize// 2)
    starty = image_shape[-2] // 2 - (cropsize// 2)
    return img[...,startx:startx + cropsize, starty:starty + cropsize]

def space_domain_mask(masks,img,size_window, device):
    #masks:num*W*H img:batch*channel*W*H output:batch*num*channel*W*H
    size_data = img.shape
    num_sample = ((torch.sum(1-masks[0, :, :]), torch.sum(1-masks[1, :, :])))
    output = img[:, None, ...].repeat_interleave(2, dim=1)
    #print(output.shape)
    for j in range(img.shape[0]):
        for i in range(masks.shape[0]):
            idy_msk, idx_msk = torch.where(masks[i, :, :] == 0)
            # neigh used to generate randomly c hosed neighboring pixel value
            idy_neigh = torch.randint(-size_window[0] // 2 + size_window[0] % 2,
                                      size_window[0] // 2 + size_window[0] % 2, (int(num_sample[i]),)).to(device)
            idx_neigh = torch.randint(-size_window[1] // 2 + size_window[1] % 2,
                                      size_window[1] // 2 + size_window[1] % 2, (int(num_sample[i]),)).to(device)
            idy_msk_neigh = idy_msk + idy_neigh
            idx_msk_neigh = idx_msk + idx_neigh
            # this could be changed, how to seek neighboring pixel value
            idy_msk_neigh = idy_msk_neigh + (idy_msk_neigh < 0) * size_data[2] - (idy_msk_neigh >= size_data[2]) * \
                        size_data[2]
            idx_msk_neigh = idx_msk_neigh + (idx_msk_neigh < 0) * size_data[3] - (idx_msk_neigh >= size_data[3]) * \
                        size_data[3]
            output[j, i, :, idy_msk, idx_msk] = img[j, :, idy_msk_neigh, idx_msk_neigh]
    return output

def reduce_tensor(tensor: torch.Tensor) -> torch.Tensor:
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.reduce_op.SUM)
    rt /= dist.get_world_size()#node number
    return rt

# def plot_slider(x,input):
#     plt.title('Reconstruction: frame %d'%(x))
#     plt.axis('off')
#     plt.imshow(input[x])
#     interactive(plot_slider, x=(0, learned_psfs_wiener_np.shape[0] - 1, 1))
#     return x
