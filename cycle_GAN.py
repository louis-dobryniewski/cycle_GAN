import torch
import torch.nn as nn
"""
class Block(nn.Module):

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, stride, 1, bias=True, padding_mode="reflect"),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x):
        return self.conv(x)
"""

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, down=True, use_act=True, **kwargs):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, padding_mode="reflect", **kwargs)
            if down
            else nn.ConvTranspose2d(in_channels, out_channels, **kwargs),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True) if use_act else nn.Identity()
        )

    def forward(self, x):
        return self.conv(x)


class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(channels, channels, kernel_size=3, padding=1),
            ConvBlock(channels, channels, use_act=False, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


class Discriminator(nn.Module):

    def __init__(self, in_channels=3, features=None):

        if not features:
            features = [64, 128, 256, 512]

        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(
                in_channels,
                features[0],
                kernel_size=4,
                stride=2,
                padding=1,
                padding_mode="reflect"
            ),
            nn.LeakyReLU(0.2),
        )

        layers = []
        in_channels = features[0]
        for feature in features[1:]:
            layers.append(ConvBlock(in_channels, feature, kernel_size=4, stride=1 if feature == features[-1] else 2))
            in_channels = feature
        layers.append(nn.Conv2d(in_channels, 1, kernel_size=4, stride=1, padding=1, padding_mode="reflect"))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = self.initial(x)
        return torch.sigmoid(self.model(x))


class Generator(nn.Module):

    def __init__(self, in_channels, num_features=64, num_residuals=9):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=7, stride=1, padding=3, padding_mode="reflect"),
            nn.ReLU(inplace=True)
        )
        self.down_blocks = nn.Sequential(*[
                ConvBlock(num_features, num_features * 2, kernel_size=3, stride=2, padding=1),
                ConvBlock(num_features * 2, num_features * 4, kernel_size=3, stride=2, padding=1)
            ])

        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(num_features*4) for _ in range(num_residuals)]
        )

        self.up_blocks = nn.Sequential(
            *[
                ConvBlock(num_features * 4, num_features * 2, down=False, kernel_size=3, stride=2, padding=1, output_padding=1),
                ConvBlock(num_features * 2, num_features, down=False, kernel_size=3, stride=2, padding=1, output_padding=1)

            ]
        )
        self.last = nn.Conv2d(num_features, in_channels, kernel_size=7, stride=1, padding=3, padding_mode="reflect")

    def forward(self, x):

        x = self.initial(x)
        x = self.down_blocks(x)
        x = self.residual_blocks(x)
        x = self.up_blocks(x)

        return torch.tanh(self.last(x))


class CycleGAN(nn.Module):

    def __init__(self, input_channels):

        super(CycleGAN, self).__init__()

        # Create two generators and two discriminators
        self.generator_AB = Generator(input_channels)
        self.generator_BA = Generator(input_channels)
        self.discriminator_A = Discriminator(input_channels)
        self.discriminator_B = Discriminator(input_channels)


    def save_checkpoint(self, checkpoint_file, gen_optimizer, disc_optimizer_A, disc_optimizer_B):
        checkpoint = {
            "state_dict": self.state_dict(),
            "gen_optimizer": gen_optimizer.state_dict(),
            "disc_optimizer_A": disc_optimizer_A.state_dict(),
            "disc_optimizer_B": disc_optimizer_B.state_dict()
        }
        torch.save(checkpoint, checkpoint_file)


    def load_checkpoint(self, checkpoint_file, gen_optimizer, disc_optimizer_A, disc_optimizer_B, device, lr=None):

            checkpoint = torch.load(checkpoint_file, map_location=device)
            self.load_state_dict(checkpoint["state_dict"])
            gen_optimizer.load_state_dict(checkpoint["gen_optimizer"])
            disc_optimizer_A.load_state_dict(checkpoint["disc_optimizer_A"])
            disc_optimizer_B.load_state_dict(checkpoint["disc_optimizer_B"])

            if lr:
                for param_group in gen_optimizer.param_groups:
                    param_group["lr"] = lr
                for param_group in disc_optimizer_A.param_groups:
                    param_group["lr"] = lr
                for param_group in disc_optimizer_B.param_groups:
                    param_group["lr"] = lr

