import os
import random
import torch


def check_create_directories(*directory_paths):
    for directory_path in directory_paths:
        # Check if the directory exists
        if not os.path.exists(directory_path):
            # If it doesn't exist, create the directory
            os.mkdir(directory_path)


class ImageBuffer:

    def __init__(self, max_size=50):

        if max_size <= 0:
            raise ValueError("max_size must be greater than 0.")

        self.max_size = max_size
        self.data = []


    def push_and_pop(self, data):
        to_return = []
        for element in data:
            element = torch.unsqueeze(element.data, 0)
            if len(self.data) < self.max_size:
                self.data.append(element)
                to_return.append(element)
            else:
                if random.uniform(0, 1) > 0.5:
                    idx = random.randint(0, self.max_size - 1)
                    tmp = self.data[idx].clone()
                    self.data[idx] = element
                    to_return.append(tmp)
                else:
                    to_return.append(element)
        return torch.cat(to_return, 0)