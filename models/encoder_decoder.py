"""Shared 3D PET/CT encoder-decoder and foundational conditioning layers."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from dynamic_network_architectures.architectures.unet import PlainConvUNet


VARIANTS=['baseline','m1_global','m1_axial','m1_largekernel','m2_highres','m2_boundary','m2_components','m3_attention','m3_film','m3_ridge','m4_ohem','m4_tversky','m4_background3']
BACKBONES=['resunet','nnunet']
def configuration(backbone,variant):
    assert backbone in BACKBONES and variant in VARIANTS
    return dict(family='patient712_module_screen_v1',backbone=backbone,variant=variant,channels=[16,32,64,128,256] if backbone=='resunet' else [32,64,128,256,320],query_patch=[96]*3,support_patch=[96]*3,support_count=2,precision='FP32',pretrained=False,query_only=False,loss='0.5BCE+0.5foregroundSoftDice; optional single auxiliary loss specified by variant',conditioning='one original stride2FG-vs-hardBG cosine prior, replaced (not stacked) for m3 variants',architecture_scope='existing residual CNN or official five-stage PlainConvUNet IN/Leaky, fixed96ROI; not full nnU-Net auto-planning')

class GlobalContextAttention(nn.Module):
    def __init__(self,c,axial=False):
        super().__init__();self.project=nn.Conv3d(c,64,1);self.norm=nn.LayerNorm(64);self.attn=nn.MultiheadAttention(64,4,batch_first=True,dropout=0.);self.out=nn.Conv3d(64,c,1);self.axial=axial
    def forward(self,x):
        y=self.project(x)
        if not self.axial:
            t=y.flatten(2).transpose(1,2);n=self.norm(t);t=self.attn(n,n,n,need_weights=False)[0];y=t.transpose(1,2).reshape_as(y)
        else:
            for axis in [2,3,4]:
                a=y.movedim(axis,-1);shape=a.shape;t=a.reshape(-1,shape[-1]).reshape(shape[0],shape[1],-1,shape[-1]).permute(0,2,3,1).reshape(-1,shape[-1],64)
                n=self.norm(t);v=self.attn(n,n,n,need_weights=False)[0]
                a=v.reshape(shape[0],-1,shape[-1],shape[1]).permute(0,3,1,2).reshape(shape);y=a.movedim(-1,axis)
        return x+.1*self.out(y)

class LocalContextRefinement(nn.Module):
    def __init__(self,c,k):
        super().__init__();self.op=nn.Sequential(nn.Conv3d(c,c,k,padding=k//2,groups=c,bias=False),nn.InstanceNorm3d(c,affine=True),nn.LeakyReLU(.01),nn.Conv3d(c,c,1))
    def forward(self,x):return x+.1*self.op(x)

class SupportCrossAttention(nn.Module):
    def __init__(self,cq,cs):
        super().__init__();self.q=nn.Linear(cq,64);self.k=nn.Linear(cs,64);self.v=nn.Linear(cs,64);self.label=nn.Embedding(2,64);self.out=nn.Conv3d(64,cq,1)
    def forward(self,q,s,mask):
        w=F.adaptive_avg_pool3d(mask.float(),s.shape[-3:]);w=torch.cat([1-w,w],1)
        mass=F.adaptive_avg_pool3d(w,(6,)*3).flatten(2)
        a=(s[:,None]*w[:,:,None]).flatten(0,1);means=F.adaptive_avg_pool3d(a,(6,)*3).reshape(s.shape[0],2,s.shape[1],216)/mass[:,:,None].clamp_min(1e-12)
        tokens=means.permute(0,1,3,2).reshape(-1,s.shape[1]);valid=mass>0;prior=valid.float()/valid.sum(-1,keepdim=True).clamp_min(1);prior=prior/(2*s.shape[0]);keep=valid.flatten();tokens=tokens[keep]
        lab=torch.arange(2,device=s.device)[None,:,None].expand(s.shape[0],2,216).reshape(-1)[keep]
        query=self.q(q.flatten(2).transpose(1,2));key=self.k(tokens);value=self.v(tokens)+self.label(lab)
        logits=query@key.T/8+prior.flatten()[keep].clamp_min(1e-30).log()[None,None];v=(logits.softmax(-1)@value).transpose(1,2).reshape(1,64,*q.shape[2:])
        return q+.1*self.out(v)

class EncoderDecoder(nn.Module):
    def __init__(self,backbone,variant):
        super().__init__();self.cfg=configuration(backbone,variant);self.variant=variant
        torch.manual_seed(torch.initial_seed())
        if backbone=='resunet':
            old=CapacityModel(42,16);self.encoder=old.encoder;self.decoder=old.decoder
        else:
            core=PlainConvUNet(input_channels=2,n_stages=5,features_per_stage=self.cfg['channels'],conv_op=nn.Conv3d,kernel_sizes=3,strides=[1,2,2,2,2],n_conv_per_stage=2,num_classes=1,n_conv_per_stage_decoder=2,conv_bias=True,norm_op=nn.InstanceNorm3d,norm_op_kwargs={'eps':1e-5,'affine':True},nonlin=nn.LeakyReLU,nonlin_kwargs={'negative_slope':.01,'inplace':True},deep_supervision=False)
            core.apply(PlainConvUNet.initialize);self.encoder=core.encoder;self.decoder=core.decoder
            for head in self.decoder.seg_layers[:-1]:
                for p in head.parameters():p.requires_grad_(False)
        c=self.cfg['channels'];self.extra=None
        if variant in ['m1_global','m1_axial']:self.extra=GlobalContextAttention(c[-1],variant=='m1_axial')
        if variant=='m1_largekernel':self.extra=LocalContextRefinement(c[-1],7)
        if variant=='m2_highres':self.extra=LocalContextRefinement(c[0],3)
        if variant=='m2_boundary':self.extra=nn.Conv3d(c[0],1,1)
        if variant=='m3_attention':self.extra=SupportCrossAttention(c[-1],c[-2])
        if variant=='m3_film':self.extra=nn.Sequential(nn.Linear(2*c[-1],128),nn.LeakyReLU(.01),nn.Linear(128,2*c[-1]))
        if variant=='m3_ridge':self.log_lambda=nn.Parameter(torch.tensor(math.log(.1)))
        if variant not in ['m3_attention','m3_film']:self.log_temperature=nn.Parameter(torch.tensor(math.log(2. if variant=='m3_ridge' else 10.)))
        self.aux=None
    def encode(self,x):
        return list(checkpoint(self.encoder,x,use_reentrant=False)) if self.training else list(self.encoder(x))
    @staticmethod
    def pool(feature,w):return (feature*w).sum((2,3,4))/w.sum((2,3,4)).clamp_min(1e-8)
    def cosine(self,q,s,mask,image):
        q=F.normalize(q,dim=1);scores=[]
        for i in range(s.shape[0]):
            fg=F.adaptive_avg_pool3d(mask[i:i+1].float(),s.shape[-3:]);p=self.pool(s[i:i+1],fg)
            eligible=mask[i:i+1]<.5;parts=[]
            if eligible.any():
                pet=image[i:i+1,1:2];values=pet[eligible];cuts=torch.quantile(values,values.new_tensor([.5,.85] if self.variant=='m4_background3' else [.85]))
                limits=[None,*cuts,None]
                for low,high in zip(limits[:-1],limits[1:]):
                    w=eligible & (pet>=low if low is not None else torch.ones_like(eligible)) & (pet<high if high is not None else torch.ones_like(eligible))
                    if w.any():parts.append(self.pool(s[i:i+1],F.adaptive_avg_pool3d(w.float(),s.shape[-3:])))
            bg=torch.cat(parts,0) if parts else self.pool(s[i:i+1],1-fg)
            a=(q*F.normalize(p,dim=1)[:,:,None,None,None]).sum(1,keepdim=True);b=(q[:,None]*F.normalize(bg,dim=1)[None,:,:,None,None,None]).sum(2).max(1,keepdim=True).values;scores.append(a-b)
        return torch.stack(scores).mean(0)*self.log_temperature.exp().clamp(max=50)
    def ridge(self,q,s,mask):
        sf=F.adaptive_avg_pool3d(s,(12,)*3).flatten(2).transpose(1,2);sf=F.normalize(sf,dim=-1);wf=F.adaptive_avg_pool3d(mask.float(),(12,)*3).flatten(2)[:,0];wb=1-wf
        wf=wf/wf.sum(-1,keepdim=True).clamp_min(1e-8);wb=wb/wb.sum(-1,keepdim=True).clamp_min(1e-8);weight=(wf+wb)/(2*s.shape[0]);target=(wf-wb)/(2*s.shape[0]);x=torch.cat([sf,torch.ones_like(sf[...,:1])],-1).flatten(0,1)
        weight=weight.flatten();target=target.flatten();c=x.shape[-1];a=x.T@(x*weight[:,None]);a=a+(self.log_lambda.exp().clamp(.001,10))*torch.eye(c,device=x.device);coef=torch.linalg.solve(a,x.T@target)
        qf=F.normalize(F.adaptive_avg_pool3d(q,(12,)*3).flatten(2).transpose(1,2),dim=-1);qf=torch.cat([qf,torch.ones_like(qf[...,:1])],-1)
        return (qf@coef).reshape(1,1,12,12,12)*self.log_temperature.exp().clamp(max=50)
    def forward(self,q,s=None,y=None):
        self.aux=None;f=self.encode(q);sf=self.encode(s[0]) if s is not None else None
        if self.variant.startswith('m1_'):f[-1]=self.extra(f[-1])
        if self.variant=='m2_highres':f[0]=self.extra(f[0])
        if self.variant=='m2_boundary':self.aux=self.extra(f[0])
        if self.variant=='m3_attention' and sf is not None:f[-1]=self.extra(f[-1],sf[-2],y[0])
        if self.variant=='m3_film' and sf is not None:
            w=F.adaptive_avg_pool3d(y[0].float(),sf[-1].shape[-3:]);p=self.pool(sf[-1],w);b=self.pool(sf[-1],1-w);v=self.extra(torch.cat([p,b],-1).mean(0,keepdim=True));gamma,beta=v.chunk(2,-1);f[-1]=f[-1]*(1+.1*gamma.tanh()[:,:,None,None,None])+.1*beta[:,:,None,None,None]
        z=checkpoint(self.decoder,f,use_reentrant=False) if self.training else self.decoder(f)
        if sf is not None and self.variant not in ['m3_attention','m3_film']:
            prior=self.ridge(f[2],sf[2],y[0]) if self.variant=='m3_ridge' else self.cosine(f[1],sf[1],y[0],s[0]);z=z+F.interpolate(prior,size=z.shape[-3:],mode='trilinear',align_corners=False)
        return z
    def objective(self,z,gt,components=None):
        p=z.sigmoid();bce=F.binary_cross_entropy_with_logits(z,gt);dice=1-(2*(p*gt).sum()+1e-5)/(p.sum()+gt.sum()+1e-5);loss=.5*bce+.5*dice
        if self.variant=='m2_boundary':
            border=gt-(1-F.max_pool3d(F.pad(1-gt,(1,)*6,value=1),3,stride=1));w=(border.numel()-border.sum())/border.sum().clamp_min(1);loss=loss+.1*F.binary_cross_entropy_with_logits(self.aux,border,pos_weight=w.clamp(1,50))
        if self.variant=='m2_components':
            assert components is not None;ids=torch.unique(components);ids=ids[ids>0];parts=[]
            for i in ids:parts.append(F.softplus(-z[components==i]).mean())
            negative=F.softplus(z[gt<.5]).mean() if (gt<.5).any() else z.sum()*0
            loss=loss+.1*(.5*torch.stack(parts).mean()+.5*negative if parts else negative)
        if self.variant=='m4_ohem':
            neg=F.softplus(z[gt<.5]);hard=neg.topk(max(1,int(neg.numel()*.1))).values.mean() if neg.numel() else z.sum()*0;pos=F.softplus(-z[gt>.5]).mean() if (gt>.5).any() else z.sum()*0;loss=loss+.1*(hard+pos)/2
        if self.variant=='m4_tversky':
            tp=(p*gt).sum();fp=(p*(1-gt)).sum();fn=((1-p)*gt).sum();loss=loss+.1*(1-(tp+1e-5)/(tp+.7*fp+.3*fn+1e-5))
        return loss

def build(backbone,variant='baseline'):return EncoderDecoder(backbone,variant)
def build_from_checkpoint(ck):
    c=ck['model_config'];assert c==configuration(c['backbone'],c['variant']);m=build(c['backbone'],c['variant']);m.load_state_dict(ck['model'],strict=True);return m
