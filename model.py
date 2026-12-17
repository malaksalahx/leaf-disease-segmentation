import cv2, numpy as np, torch, torch.nn as nn
SIZE = 256

def block(i, o):  # two 3x3 'same' convs: output size = (N-3+2)/1+1 = N
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

class UNet(nn.Module):
    def __init__(self, f=32):
        super().__init__()
        c = [f, f*2, f*4, f*8, f*16]
        self.enc = nn.ModuleList([block(i, o) for i, o in zip([3]+c[:3], c[:4])])
        self.pool = nn.MaxPool2d(2)
        self.mid = block(c[3], c[4])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i+1], c[i], 2, 2) for i in (3,2,1,0)])
        self.dec = nn.ModuleList([block(c[i]*2, c[i]) for i in (3,2,1,0)])
        self.out = nn.Conv2d(f, 1, 1)  # logits; sigmoid applied outside

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x); skips.append(x); x = self.pool(x)
        x = self.mid(x)
        for up, dec, s in zip(self.up, self.dec, skips[::-1]):
            x = dec(torch.cat([up(x), s], 1))
        return self.out(x)

def preprocess(rgb):
    x = cv2.resize(rgb, (SIZE, SIZE)).astype(np.float32) / 255
    return torch.from_numpy(x.transpose(2, 0, 1))
