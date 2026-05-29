import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.net = nn.Sequential(
            self.conv1,
            nn.ReLU(inplace=True),
            self.conv2,
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)
    

class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = DoubleConv(3, 16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(16, 32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConv(32, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(64, 32)

        self.up2 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(32, 16)

        self.out_conv = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        #Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        b = self.bottleneck(p2)

        u1 = self.up1(b)
        cat1 = torch.cat([u1, e2], dim=1)
        d1 = self.dec1(cat1)

        u2 = self.up2(d1)
        cat2 = torch.cat([u2, e1], dim=1)
        d2 = self.dec2(cat2)

        logits = self.out_conv(d2)
        
        return logits


if __name__ == "__main__":
    x = torch.randn(4, 3, 256, 256)

    model = TinyUNet()
    logits = model(x)

    print("input:", x.shape)
    print("output:", logits.shape)