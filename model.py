import torch
import torch.nn as nn

#Section Architecture du réseau de neurones

class UnetCNN5(nn.Module) :
    def __init__(self, num_classes = 55):
        super().__init__()

        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32 #16
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32 #16
                           ),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32 #16
                      , out_channels=32 #16
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32 #16
                           ),
            nn.ReLU(inplace=True)  
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(in_channels=32 #16
                      , out_channels=64 #32
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64 #32
                           ),
            nn.ReLU(inplace=True), 
            nn.Conv2d(in_channels=64 #32
                      , out_channels=64 #32
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64 #32
                           ),
            nn.ReLU(inplace=True),
        )

        self.down3 = nn.Sequential(
            nn.Conv2d(in_channels=64 #32
                      , out_channels=128 #64
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128 #64
                           ),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128 #64
                      , out_channels=128 #64
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128 #64
                           ),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.15),

        )

        self.down4 = nn.Sequential(
            nn.Conv2d(in_channels=128 #64
                      , out_channels=256 #128
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(256 #128
                           ),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=256 #128
                      , out_channels=256 #128
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(256 #128
                           ),
            nn.ReLU(inplace=True),
        )
        
        self.down5 = nn.Sequential(      #Ajout d'une nouvelle couche
            nn.Conv2d(in_channels = 256,
                      out_channels=512,
                      kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(512
                           ),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=512,
                      out_channels=512,
                      kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.up1 = nn.Sequential(
            nn.Conv2d(in_channels=768 #192
                      , out_channels = 256 #64
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(256 #64
                           ),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=256 #64
                      , out_channels=256 #64
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(256 #64
                           ),
            nn.ReLU(inplace=True),

        )

        self.up2 = nn.Sequential(
            nn.Conv2d(in_channels=384 #96
                      , out_channels= 128 #32
                      , kernel_size = 3, padding=1, stride=1),
            nn.BatchNorm2d(128 #32
                           ),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128 #32
                      , out_channels=128 #32
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128 #32
                           ),
            nn.ReLU(inplace=True),

        )

        self.up3 = nn.Sequential(
            nn.Conv2d(in_channels=192 #48
                      , out_channels=64 #16
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64 #16
                           ),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64 #16
                      , out_channels=64 #16
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64 #16
                           ),
            nn.ReLU(inplace=True),
        )

        self.up4 = nn.Sequential(  #Ajout d'une nouvelle couche
            nn.Conv2d(in_channels=96 #48
                      , out_channels=32 #16
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32 #16
                           ),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32 #16
                      , out_channels=32 #16
                      , kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32 #16
                           ),
            nn.ReLU(inplace=True),
            )

        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.finalconv = nn.Conv2d(in_channels = 32 #16
                                   , out_channels=num_classes, kernel_size=1, stride=1)


    def forward(self, x):
        x = self.down1(x)
        x_concatdown1 = x
        x = self.pool(x)

        x = self.down2(x)
        x_concatdown2 = x
        x = self.pool(x)

        x = self.down3(x)
        x_concatdown3 = x
        x = self.pool(x)

        x = self.down4(x)
        x_concatdown4 = x
        x = self.pool(x)

        x = self.down5(x)
        x = self.upsample(x)
        x = torch.cat([x,x_concatdown4], dim=1)

        x = self.up1(x)
        x = self.upsample(x)
        x = torch.cat([x, x_concatdown3], dim=1)

        x = self.up2(x)
        x = self.upsample(x)
        x = torch.cat([x, x_concatdown2], dim=1)

        x = self.up3(x)
        x = self.upsample(x)
        x = torch.cat([x, x_concatdown1], dim=1)

        x = self.up4(x)
        x = self.finalconv(x)
        return x


class UnetCNN(nn.Module):
    def __init__(self, num_classes=55):
        super().__init__()

        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.down3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.15),
        )

        self.down4 = nn.Sequential(  # goulot d'étranglement
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.15),
        )

        self.up1 = nn.Sequential(  # 256 (upsample down4) + 128 (skip down3)
            nn.Conv2d(in_channels=384, out_channels=128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.15),
        )

        self.up2 = nn.Sequential(  # 128 (upsample) + 64 (skip down2)
            nn.Conv2d(in_channels=192, out_channels=64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.Sequential(  # 64 (upsample) + 32 (skip down1)
            nn.Conv2d(in_channels=96, out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.finalconv = nn.Conv2d(in_channels=32, out_channels=num_classes, kernel_size=1, stride=1)

    def forward(self, x):
        x = self.down1(x)
        x_concatdown1 = x
        x = self.pool(x)

        x = self.down2(x)
        x_concatdown2 = x
        x = self.pool(x)

        x = self.down3(x)
        x_concatdown3 = x
        x = self.pool(x)

        x = self.down4(x)
        x = self.upsample(x)
        x = torch.cat([x, x_concatdown3], dim=1)

        x = self.up1(x)
        x = self.upsample(x)
        x = torch.cat([x, x_concatdown2], dim=1)

        x = self.up2(x)
        x = self.upsample(x)
        x = torch.cat([x, x_concatdown1], dim=1)

        x = self.up3(x)
        x = self.finalconv(x)
        return x