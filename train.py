from dataset import HorseZebraDataset, transforms
from cycle_GAN import CycleGAN
from utils import check_create_directories, ImageBuffer

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from torch.optim.lr_scheduler import LambdaLR
from torch.amp import autocast, GradScaler

from itertools import chain
from tqdm import tqdm

SAVE_DIR = 'saved_images'
CHECKPOINT_DIR = 'checkpoints'

TRAIN_DIR = "data/train"
DATASET_PATH = "/Users/louis/DATASETS/horse2zebra"
VAL_DIR = "data/val"
CHECKPOINT = CHECKPOINT_DIR + "/model.pth.tar"

LOAD_MODEL = True
SAVE_MODEL = True

BATCH_SIZE = 1
LEARNING_RATE = 0.0002
BETAS = (0.5, 0.999)
LAMBDA_IDENTITY = 0.5
LAMBDA_CYCLE = 10
NUM_WORKERS = 10
NUM_EPOCHS = 200
WARMUP_EPOCHS = 100

def compute_discriminator_loss(A, A_fake, loss):
    A_real_loss = loss(A, torch.ones_like(A))
    A_fake_loss = loss(A_fake, torch.zeros_like(A_fake))
    return A_real_loss + A_fake_loss


def compute_generator_loss(pred_fake_A, pred_fake_B, loss):
    A_fake_loss = loss(pred_fake_A, torch.ones_like(pred_fake_A))
    B_fake_loss = loss(pred_fake_B, torch.ones_like(pred_fake_B))
    return A_fake_loss + B_fake_loss


def compute_cycle_loss(A, cycle_A, B, cycle_B, loss):
    cycle_loss_a = loss(A, cycle_A)
    cycle_loss_b = loss(B, cycle_B)
    return cycle_loss_a + cycle_loss_b


def compute_identity_loss(identity_X, identity_Y, real_X, real_Y, loss):
    loss_Y_identity = loss(identity_Y, real_Y)
    loss_X_identity = loss(identity_X, real_X)
    return loss_X_identity + loss_Y_identity


def lr_lambda(current_epoch):
    # Lambda function for LR scheduling
    decay_epochs = NUM_EPOCHS - WARMUP_EPOCHS

    if current_epoch < WARMUP_EPOCHS:
        return 1.0  # Constant LR until warmup is finished
    elif current_epoch < NUM_EPOCHS:
        decay_progress = (current_epoch - WARMUP_EPOCHS) / decay_epochs
        return 1.0 - decay_progress  # Linear decay from 1 to 0
    else:
        return 0.0  # Learning rate stays at 0 after training

if __name__ == "__main__":

    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"

    print(f"Using device: {DEVICE}")

    check_create_directories(SAVE_DIR, CHECKPOINT_DIR)

    dataset = HorseZebraDataset(
            root_horse=DATASET_PATH+"/trainA",
            root_zebra=DATASET_PATH+"/trainB",
            transform=transforms)

    val_dataset = HorseZebraDataset(
            root_horse=DATASET_PATH+"/testA",
            root_zebra=DATASET_PATH+"/testB",
            transform=transforms)

    data_loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True if DEVICE == "cuda" else False,
        )

    # Initialize the CycleGAN model, optimizers, and loss functions
    cycle_gan = CycleGAN(input_channels=3).to(DEVICE)

    optimizer_generator = torch.optim.Adam(
        chain(cycle_gan.generator_AB.parameters(), cycle_gan.generator_BA.parameters()),
        lr=LEARNING_RATE,
        betas=BETAS
    )

    optimizer_discriminator_A = torch.optim.Adam(
        cycle_gan.discriminator_A.parameters(),
        lr=LEARNING_RATE,
        betas=BETAS
    )

    optimizer_discriminator_B = torch.optim.Adam(
        cycle_gan.discriminator_B.parameters(),
        lr=LEARNING_RATE,
        betas=BETAS
    )

    criterion_adversarial = nn.MSELoss()
    criterion_cycle = nn.L1Loss()
    criterion_identity = nn.L1Loss()

    # Initialise learning rate scheduler
    lr_scheduler_generator = LambdaLR(optimizer_generator, lr_lambda=lr_lambda)
    lr_scheduler_discriminator_A = LambdaLR(optimizer_discriminator_A, lr_lambda=lr_lambda)
    lr_scheduler_discriminator_B = LambdaLR(optimizer_discriminator_B, lr_lambda=lr_lambda)

    # Define gradient scaler for use with autocast
    scaler = GradScaler(device=DEVICE)

    if LOAD_MODEL:
        try:
            cycle_gan.load_checkpoint(checkpoint_file=CHECKPOINT,
                                      gen_optimizer=optimizer_generator,
                                      disc_optimizer_A=optimizer_discriminator_A,
                                      disc_optimizer_B=optimizer_discriminator_B,
                                      device=DEVICE
                                      )
        except FileNotFoundError:
            print("No checkpoint file found")

    fake_A_buffer = ImageBuffer(max_size=50)
    fake_B_buffer = ImageBuffer(max_size=50)

    # Training loop
    for epoch in range(NUM_EPOCHS):

        loop = tqdm(data_loader, leave=True)
        print(f"Epoch {epoch}")

        for index, batch in enumerate(loop):

            # Train Generators
            optimizer_generator.zero_grad()

            with autocast(device_type=DEVICE):
                real_A, real_B = batch
                real_A, real_B = real_A.to(DEVICE), real_B.to(DEVICE)

                # Translate images from domain A to B
                fake_B = cycle_gan.generator_AB(real_A)
                fake_A = cycle_gan.generator_BA(real_B)

                # Generate identity images and the identity loss
                if LAMBDA_IDENTITY > 0:

                    identity_A = cycle_gan.generator_BA(real_A)
                    identity_B = cycle_gan.generator_AB(real_B)

                    identity_loss = compute_identity_loss(identity_A, identity_B, real_A, real_B, loss=criterion_identity)
                else:
                    identity_loss = 0

                # Pass through discriminators
                pred_fake_A = cycle_gan.discriminator_A(fake_A)
                pred_fake_B = cycle_gan.discriminator_B(fake_B)

                # Translate generated images back to the original domain
                reconstructed_A = cycle_gan.generator_BA(fake_B)
                reconstructed_B = cycle_gan.generator_AB(fake_A)

                # Calculate adversarial loss
                loss_adversarial = compute_generator_loss(pred_fake_A, pred_fake_B, loss=criterion_adversarial)

                # Calculate cycle loss
                loss_cycle = compute_cycle_loss(real_A, reconstructed_A, real_B, reconstructed_B, loss=criterion_cycle)

                # Calculate total generator loss
                loss_generator = loss_adversarial + (LAMBDA_CYCLE * loss_cycle) + (LAMBDA_IDENTITY * identity_loss)

            # Backpropagation - Generators
            scaler.scale(loss_generator).backward()
            scaler.step(optimizer_generator)
            scaler.update()

            #Train Discriminators
            optimizer_discriminator_A.zero_grad()
            optimizer_discriminator_B.zero_grad()

            with autocast(device_type=DEVICE):

                fake_B_detached = fake_B.detach()
                fake_A_detached = fake_A.detach()

                fake_A_detached = fake_A_buffer.push_and_pop(fake_A_detached)
                fake_B_detached = fake_B_buffer.push_and_pop(fake_B_detached)

                pred_fake_A = cycle_gan.discriminator_A(fake_A_detached)
                pred_fake_B = cycle_gan.discriminator_B(fake_B_detached)

                pred_real_A = cycle_gan.discriminator_A(real_A)
                pred_real_B = cycle_gan.discriminator_B(real_B)

                # Calculate loss for discriminators
                loss_discriminator_A = compute_discriminator_loss(pred_real_A, pred_fake_A, loss=criterion_adversarial)
                loss_discriminator_B = compute_discriminator_loss(pred_real_B, pred_fake_B, loss=criterion_adversarial)

            # Backpropagation - Discriminators
            scaler.scale(loss_discriminator_A).backward()
            scaler.step(optimizer_discriminator_A)
            scaler.update()

            scaler.scale(loss_discriminator_B).backward()
            scaler.step(optimizer_discriminator_B)
            scaler.update()

            if index == len(loop)-1:
                with torch.no_grad():
                    save_image(torch.cat((real_A, fake_B, reconstructed_A)) * 0.5 + 0.5,
                               f"{SAVE_DIR}/epoch_{epoch}_generated_B.png")
                    save_image(torch.cat((real_B, fake_A, reconstructed_B)) * 0.5 + 0.5,
                               f"{SAVE_DIR}/epoch_{epoch}_generated_A.png")

        print(f'Generator Loss: {loss_generator}  Discriminator A Loss: {loss_discriminator_A}  Discriminator B Loss: {loss_discriminator_B}')

        if SAVE_MODEL:
            cycle_gan.save_checkpoint(CHECKPOINT, optimizer_generator, optimizer_discriminator_A, optimizer_discriminator_B)

        lr_scheduler_generator.step()
        lr_scheduler_discriminator_A.step()
        lr_scheduler_discriminator_B.step()